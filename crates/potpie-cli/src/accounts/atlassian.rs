//! `potpie jira` and `potpie confluence`: an API token for one site. The two
//! products keep separate accounts, even for the same token.

use clap::Subcommand;
use reqwest::Url;
use serde_json::{json, Map, Value};

use super::{ask, ask_secret, choose, denied, field, is_safe, label, not_connected, record};
use super::{show_page, signed_out, signed_out_row, text, unread, Accounts, Context, Reply};
use crate::client::ClientError;
use crate::documents::limit;

const TOKEN_PAGE: &str = "https://id.atlassian.com/manage-profile/security/api-tokens";
const EXCERPT: usize = 280;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Product {
    Jira,
    Confluence,
}

#[derive(Debug, Subcommand)]
pub enum AtlassianCmd {
    /// Connect a site with an Atlassian API token.
    Login {
        /// Sign in again, although a site is connected.
        #[arg(long)]
        force: bool,
        /// The e-mail address of the Atlassian account.
        #[arg(long)]
        email: Option<String>,
        /// The token, or `-` to read it from stdin.
        #[arg(long)]
        api_token: Option<String>,
        /// The site, such as `myteam` for myteam.atlassian.net.
        #[arg(long)]
        site_subdomain: Option<String>,
    },
    /// Remove the stored account.
    Logout,
    /// List the projects or spaces that you can read.
    Ls {
        #[arg(long, short = 'n', default_value_t = 50, value_parser = limit(50))]
        limit: u64,
    },
    /// Choose a project or space, and list its latest issues or pages.
    Select {
        /// The key of the project or space.
        #[arg(long, short)]
        key: Option<String>,
        #[arg(long, short = 'n', default_value_t = 10, value_parser = limit(50))]
        limit: u64,
    },
}

impl Product {
    const fn name(self) -> &'static str {
        match self {
            Self::Jira => "jira",
            Self::Confluence => "confluence",
        }
    }

    const fn secret(self) -> &'static str {
        match self {
            Self::Jira => "jira_api_token",
            Self::Confluence => "confluence_api_token",
        }
    }

    /// The name under which the chosen project or space is stored.
    const fn choice(self) -> &'static str {
        match self {
            Self::Jira => "jira_project",
            Self::Confluence => "confluence_space",
        }
    }

    fn code(self, what: &str) -> String {
        format!("{}_{what}", self.name())
    }
}

/// A site and the account that opens it.
struct Site {
    email: String,
    token: String,
    url: String,
    cloud: String,
    choice: Option<String>,
}

pub async fn run(
    context: &Context,
    product: Product,
    action: AtlassianCmd,
) -> Result<Value, ClientError> {
    match action {
        AtlassianCmd::Login {
            force,
            email,
            api_token,
            site_subdomain,
        } => {
            let given = email.zip(api_token).zip(site_subdomain);
            login(context, product, force, given).await
        }
        AtlassianCmd::Logout => context.store.change(|accounts| {
            let had = site(accounts, product).is_some();
            accounts.forget_secret(product.secret());
            accounts.forget_provider(product.name());
            Ok(signed_out(product.name(), had))
        }),
        AtlassianCmd::Ls { limit } => {
            let code = product.code("workspace_list_failed");
            let site = connected(context, product, &code)?;
            let rows = places(context, product, &site, limit).await;
            let rows = rows.map_err(|reason| unread(&code, reason))?;
            let name = match product {
                Product::Jira => "projects",
                Product::Confluence => "spaces",
            };
            Ok(json!({ "ok": true, "provider": product.name(), name: rows }))
        }
        AtlassianCmd::Select { key, limit } => select(context, product, key, limit).await,
    }
}

fn site(accounts: &Accounts, product: Product) -> Option<Site> {
    let entry = Value::Object(accounts.provider(product.name()));
    Some(Site {
        email: text(&entry["account"], "email")?,
        token: accounts.secret(product.secret())?,
        url: text(&entry["site"], "site_url")?,
        cloud: text(&entry["site"], "cloud_id")?,
        choice: text(&entry["workspaces"], product.choice()),
    })
}

fn connected(context: &Context, product: Product, code: &str) -> Result<Site, ClientError> {
    site(&context.store.load()?, product).ok_or_else(|| {
        let name = product.name();
        unread(code, not_connected(name)).next(format!("run 'potpie {name} login'"))
    })
}

pub fn status(accounts: &Accounts, product: Product) -> Value {
    if site(accounts, product).is_none() {
        return signed_out_row(product.name(), "api_token");
    }
    let entry = Value::Object(accounts.provider(product.name()));
    let site = &entry["site"];
    json!({
        "provider": product.name(),
        "authenticated": true,
        "auth_type": "api_token",
        "email": entry["account"]["email"],
        "site_url": site["site_url"],
        "site_name": site["site_name"],
        "cloud_id": site["cloud_id"],
        "stored_at": entry["stored_at"],
        "token_storage": "file",
    })
}

pub async fn verify(context: &Context, product: Product) -> Result<String, ClientError> {
    let code = product.code("authentication_failed");
    let site = connected(context, product, &code)?;
    let checked = check(context, product, &site.email, &site.token, &site.cloud).await;
    checked.map_err(|reason| denied(&code, reason))?;
    Ok(format!("ok ({} @ {})", site.email, site.url))
}

/// Reads one row through the gateway, and returns the kind of token that it
/// took. A token with scopes opens only the gateway, and some only as a bearer.
async fn check(
    context: &Context,
    product: Product,
    email: &str,
    token: &str,
    cloud: &str,
) -> Result<&'static str, String> {
    let api = &context.services.atlassian_api;
    let paths = match product {
        Product::Jira => [
            "rest/api/3/project/search?maxResults=1",
            "rest/api/3/myself",
        ],
        Product::Confluence => ["wiki/rest/api/space?limit=1", "wiki/rest/api/user/current"],
    };
    let mut last = 0;
    for path in paths {
        let url = format!("{api}/ex/{}/{cloud}/{path}", product.name());
        for kind in ["classic", "bearer"] {
            let request = context.http.get(&url);
            let request = match kind {
                "classic" => request.basic_auth(email, Some(token)),
                _ => request.bearer_auth(token),
            };
            let reply = context.send(request).await?;
            if reply.is_ok() {
                return Ok(kind);
            }
            // A 403 says more than the 401 of the other kind.
            if last != 403 {
                last = reply.status;
            }
            if reply.status != 401 {
                break;
            }
        }
    }
    let name = label(product.name());
    Err(match last {
        401 => "Atlassian does not accept this e-mail address and token".to_owned(),
        403 => format!("the token has no scope to read {name}"),
        404 => format!("this account cannot open {name} on this site"),
        status => format!("Atlassian answered HTTP {status}"),
    })
}

/// The address of `myteam`, `myteam.atlassian.net` or a page of it.
fn site_url(typed: &str) -> Option<String> {
    let typed = typed.trim().to_lowercase();
    let host = typed
        .split_once("://")
        .map_or(typed.as_str(), |(_, rest)| rest);
    let host = host.split('/').next()?;
    let name = host.strip_suffix(".atlassian.net").unwrap_or(host);
    let is_plain = |c: char| c.is_ascii_alphanumeric() || c == '-';
    let is_name = !name.is_empty() && !name.starts_with('-') && name.chars().all(is_plain);
    is_name.then(|| format!("https://{name}.atlassian.net"))
}

async fn login(
    context: &Context,
    product: Product,
    force: bool,
    given: Option<((String, String), String)>,
) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    if site(&accounts, product).is_some() && !force {
        let row = status(&accounts, product);
        return Ok(json!({
            "ok": true,
            "already_connected": true,
            "provider": product.name(),
            "site_url": row["site_url"],
            "site_name": row["site_name"],
            "cloud_id": row["cloud_id"],
        }));
    }
    let (email, token, typed) = match given {
        Some(((email, token), typed)) => (email, super::given(&token)?, typed),
        None if context.can_ask() => {
            show_page(TOKEN_PAGE);
            super::say("A token without scopes opens both Jira and Confluence.");
            let token = ask_secret("API token")?;
            let email = ask("E-mail address of the Atlassian account", None)?;
            (
                email,
                token,
                ask("Site, such as myteam for myteam.atlassian.net", None)?,
            )
        }
        None => {
            return Err(ClientError::validation(
                product.code("authentication_requires_a_terminal"),
                "Run it in a terminal, or pass --email, --api-token and --site-subdomain.",
            ))
        }
    };
    let failed = |reason: String| denied(&product.code("authentication_failed"), reason);
    let url = site_url(&typed).ok_or_else(|| failed(format!("'{typed}' is not a site name")))?;
    connect(context, product, email.trim(), &token, &url)
        .await
        .map_err(failed)?;
    let row = status(&context.store.load()?, product);
    Ok(json!({
        "ok": true,
        "provider": product.name(),
        "token_style": field(&context.store.load()?.provider(product.name()), "token_style"),
        "site_url": row["site_url"],
        "site_name": row["site_name"],
        "cloud_id": row["cloud_id"],
        "path": context.path(),
        "token_storage": "file",
        "product_verified": product.name(),
    }))
}

pub(super) async fn connect(
    context: &Context,
    product: Product,
    email: &str,
    token: &str,
    url: &str,
) -> Result<(), String> {
    let tenant = context.http.get(format!("{url}/_edge/tenant_info"));
    let tenant = context.send(tenant).await?;
    let cloud = text(&tenant.body, "cloudId").filter(|_| tenant.is_ok());
    let cloud = cloud.filter(|id| id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
    let cloud = cloud.ok_or_else(|| format!("there is no Atlassian site at {url}"))?;
    let kind = check(context, product, email, token, &cloud).await?;
    let host = Url::parse(url).ok();
    let host = host.as_ref().and_then(Url::host_str).unwrap_or_default();
    let name = host.trim_end_matches(".atlassian.net").to_owned();
    let saved = context.store.change(|accounts| {
        let prior = accounts.provider(product.name());
        let mut entry = record(
            product.name(),
            "atlassian.net",
            "api_token",
            "classic_api_token",
            &prior,
        );
        entry.insert("token_style".to_owned(), kind.into());
        entry.insert("account".to_owned(), json!({ "email": email }));
        let site = json!({ "cloud_id": cloud, "site_url": url, "site_name": name });
        entry.insert("site".to_owned(), site);
        accounts.set_secret(product.secret(), token);
        accounts.set_provider(product.name(), entry);
        Ok(())
    });
    saved.map_err(|error| error.message)
}

/// Reads a path from the site or the gateway, whichever answers. A token
/// without scopes opens both, and one with scopes only the gateway.
async fn read(
    context: &Context,
    product: Product,
    site: &Site,
    path: &str,
    query: &[(&str, &str)],
) -> Result<Value, String> {
    let gateway = format!(
        "{}/ex/{}/{}",
        context.services.atlassian_api,
        product.name(),
        site.cloud
    );
    let explain = |reply: &Reply| {
        let said = reply.body["errorMessages"][0].as_str().map(str::to_owned);
        said.unwrap_or_else(|| reply.said(&["message"]))
    };
    let mut last = format!("{} is not https://", site.url);
    for (base, bearer) in [(&site.url, false), (&gateway, false), (&gateway, true)] {
        if !is_safe(base) {
            continue;
        }
        let request = context.http.get(format!("{base}/{path}")).query(query);
        let request = match bearer {
            true => request.bearer_auth(&site.token),
            false => request.basic_auth(&site.email, Some(&site.token)),
        };
        match context.send(request).await {
            Ok(reply) if reply.is_ok() && reply.body.is_object() => return Ok(reply.body),
            Ok(reply) => last = explain(&reply),
            Err(reason) => last = reason,
        }
    }
    Err(format!("{} did not answer: {last}", label(product.name())))
}

/// The projects of Jira, or the spaces of Confluence.
async fn places(
    context: &Context,
    product: Product,
    site: &Site,
    limit: u64,
) -> Result<Vec<Value>, String> {
    let limit = limit.to_string();
    let (path, size, list) = match product {
        Product::Jira => ("rest/api/3/project/search", "maxResults", "values"),
        Product::Confluence => ("wiki/rest/api/space", "limit", "results"),
    };
    let answer = read(context, product, site, path, &[(size, &limit)]).await?;
    let rows = answer[list].as_array().cloned().unwrap_or_default();
    let rows = rows.iter().filter_map(|row| {
        let key = text(row, "key")?;
        Some(match product {
            Product::Jira => json!({
                "key": key,
                "name": row["name"],
                "type": text(row, "projectTypeKey").or_else(|| text(row, "style")),
                "lead": row["lead"]["displayName"],
                "url": format!("{}/browse/{key}", site.url),
            }),
            Product::Confluence => json!({
                "key": key,
                "name": row["name"],
                "type": row["type"],
                "webui": row["_links"]["webui"],
                "url": page_url(&site.url, &row["_links"]["webui"]),
            }),
        })
    });
    Ok(rows.collect())
}

async fn select(
    context: &Context,
    product: Product,
    key: Option<String>,
    limit: u64,
) -> Result<Value, ClientError> {
    let code = product.code("fetch_failed");
    let failed = |reason: String| unread(&code, reason);
    let site = connected(context, product, &code)?;
    let asks = context.can_ask() && key.is_none();
    let key = key.or(site.choice.clone().filter(|_| !asks));
    let key = key
        .map(|key| key.trim().to_uppercase())
        .filter(|key| !key.is_empty());
    if key.is_none() && !asks {
        return Err(
            failed("only a person at a terminal can choose".to_owned()).next(format!(
                "run 'potpie {} select --key <key>'",
                product.name()
            )),
        );
    }
    if let Some(key) = &key {
        // A personal space starts with `~`. Nothing else may enter a query.
        let is_plain = |c: char| c.is_ascii_alphanumeric() || "_-~.".contains(c);
        if !key.chars().all(is_plain) {
            return Err(ClientError::validation(
                "validation_error",
                format!("'{key}' is not a key"),
            ));
        }
    }
    let places = places(context, product, &site, 50).await.map_err(failed)?;
    let place = match key {
        // A site can have more places than one page of them.
        Some(key) => {
            let known = places.into_iter().find(|row| row["key"] == *key);
            known.unwrap_or_else(|| json!({ "key": key, "name": key }))
        }
        None if places.is_empty() => {
            return Err(failed(
                "this account can open nothing on this site".to_owned(),
            ))
        }
        None => choose(label(product.name()), &places, "key")?,
    };
    let key = text(&place, "key").unwrap_or_default();
    let items = match product {
        Product::Jira => issues(context, &site, &key, limit).await,
        Product::Confluence => pages(context, &site, &key, limit).await,
    };
    let items = items.map_err(failed)?;
    context.store.change(|accounts| {
        let mut entry = accounts.provider(product.name());
        let mut chosen = super::as_map(entry.remove("workspaces").unwrap_or_default());
        chosen.insert(product.choice().to_owned(), key.clone().into());
        entry.insert("workspaces".to_owned(), chosen.into());
        accounts.set_provider(product.name(), entry);
        Ok(())
    })?;
    Ok(json!({
        "ok": true,
        "provider": product.name(),
        "product": product.name(),
        "workspace_key": key,
        "workspace_name": place["name"],
        "items": items,
    }))
}

async fn issues(
    context: &Context,
    site: &Site,
    project: &str,
    limit: u64,
) -> Result<Vec<Value>, String> {
    let jql = format!("project = \"{project}\" ORDER BY updated DESC");
    let limit = limit.to_string();
    let query = [
        ("jql", jql.as_str()),
        ("maxResults", &limit),
        (
            "fields",
            "summary,status,created,updated,project,assignee,reporter,priority,issuetype,\
             description",
        ),
    ];
    let answer = read(
        context,
        Product::Jira,
        site,
        "rest/api/3/search/jql",
        &query,
    )
    .await?;
    let rows = answer["issues"].as_array().cloned().unwrap_or_default();
    let person = |value: &Value| text(value, "displayName").or_else(|| text(value, "emailAddress"));
    let rows = rows.iter().map(|row| {
        let fields = &row["fields"];
        let mut words = String::new();
        plain(&fields["description"], &mut words);
        let key = text(row, "key");
        json!({
            "key": key,
            "summary": fields["summary"],
            "status": fields["status"]["name"],
            "project": fields["project"]["key"],
            "created": moment(&fields["created"]),
            "updated": moment(&fields["updated"]),
            "assignee": person(&fields["assignee"]),
            "reporter": person(&fields["reporter"]),
            "priority": fields["priority"]["name"],
            "type": fields["issuetype"]["name"],
            "url": key.map(|key| format!("{}/browse/{key}", site.url)),
            "description": excerpt(&words),
        })
    });
    Ok(rows.collect())
}

async fn pages(
    context: &Context,
    site: &Site,
    space: &str,
    limit: u64,
) -> Result<Vec<Value>, String> {
    let limit = limit.to_string();
    let query = [
        ("spaceKey", space),
        ("type", "page"),
        ("limit", &limit),
        (
            "expand",
            "body.storage,version,history.lastUpdated,history.createdDate,history.createdBy",
        ),
    ];
    let product = Product::Confluence;
    let answer = read(context, product, site, "wiki/rest/api/content", &query).await?;
    let rows = answer["results"].as_array().cloned().unwrap_or_default();
    let when = |value: &Value| {
        let named = text(value, "friendlyWhen").or_else(|| text(value, "when"));
        named.or_else(|| value.as_str().map(str::to_owned))
    };
    let rows = rows.iter().map(|row| {
        let (history, version) = (&row["history"], &row["version"]);
        let changed = &history["lastUpdated"];
        let body = row["body"]["storage"]["value"].as_str().unwrap_or_default();
        json!({
            "id": row["id"],
            "title": row["title"],
            "space": space,
            "status": row["status"],
            "updated": when(changed).or_else(|| when(version)),
            "updated_by": text(&changed["by"], "displayName"),
            "created": when(&history["createdDate"]),
            "created_by": text(&history["createdBy"], "displayName"),
            "excerpt": excerpt(&without_tags(body)),
            "url": page_url(&site.url, &row["_links"]["webui"]),
        })
    });
    Ok(rows.collect())
}

fn page_url(site: &str, path: &Value) -> String {
    let path = path.as_str().unwrap_or_default().trim_start_matches('/');
    match path {
        "" => site.to_owned(),
        _ if path.starts_with("http") => path.to_owned(),
        _ if path.starts_with("wiki/") => format!("{site}/{path}"),
        _ => format!("{site}/wiki/{path}"),
    }
}

/// `2026-01-02T03:04:05.000+0000` as `2026-01-02 03:04:05`.
fn moment(value: &Value) -> Option<String> {
    let (date, time) = value.as_str()?.split_once('T')?;
    let time = time.split(['.', '+', '-', 'Z']).next()?;
    Some(format!("{date} {time}"))
}

/// The words of a document of Atlassian. Its blocks do not end with a space.
fn plain(node: &Value, words: &mut String) {
    match node {
        Value::String(text) => words.push_str(text),
        Value::Object(node) => {
            let node: &Map<_, _> = node;
            if let Some(Value::String(text)) = node.get("text") {
                words.push_str(text);
            }
            let children = node.get("content").and_then(Value::as_array);
            for child in children.into_iter().flatten() {
                plain(child, words);
            }
            if node.get("type").is_some_and(|kind| kind != "text") {
                words.push(' ');
            }
        }
        _ => {}
    }
}

fn without_tags(html: &str) -> String {
    let mut words = String::new();
    let mut in_tag = false;
    for character in html.chars() {
        match character {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                words.push(' ');
            }
            _ if !in_tag => words.push(character),
            _ => {}
        }
    }
    let names = [
        ("&nbsp;", " "),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&rsquo;", "\u{2019}"),
        ("&ndash;", "\u{2013}"),
        ("&mdash;", "\u{2014}"),
        ("&amp;", "&"),
    ];
    let replace = |text: String, (name, value): (&str, &str)| text.replace(name, value);
    names.into_iter().fold(words, replace)
}

fn excerpt(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= EXCERPT {
        return text;
    }
    let short: String = text.chars().take(EXCERPT - 3).collect();
    format!("{}...", short.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_name_cannot_lead_elsewhere() {
        assert_eq!(site_url("Acme").unwrap(), "https://acme.atlassian.net");
        assert_eq!(
            site_url("https://acme.atlassian.net/jira/x").unwrap(),
            "https://acme.atlassian.net"
        );
        for typed in ["", "evil.com", "a@b", "acme.atlassian.net.evil.com", "-a"] {
            assert_eq!(site_url(typed), None, "{typed}");
        }
    }

    #[test]
    fn a_page_and_an_issue_become_short_plain_text() {
        let html = "<p>One &amp;lt; two</p><p>three</p>";
        assert_eq!(excerpt(&without_tags(html)), "One &lt; two three");
        let node = json!({ "type": "doc", "content": [
            { "type": "paragraph", "content": [{ "type": "text", "text": "a" }] },
            { "type": "paragraph", "content": [{ "type": "text", "text": "b" }] },
        ] });
        let mut words = String::new();
        plain(&node, &mut words);
        assert_eq!(excerpt(&words), "a b");
        assert_eq!(excerpt(&"é".repeat(300)).chars().count(), 280);
    }
}
