//! What a host tells an agent without being asked (`NDG-1` to `NDG-4`).
//!
//! A harness hook forwards an event, and this decides what follows: some views
//! to read, or an instruction to record something. No model is involved.

/// A moment in the work of an agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// An agent session begins.
    SessionStart,
    /// An edit is about to start.
    PreEdit,
    /// A deployment is about to start.
    PreDeploy,
    /// A test reported a failure.
    TestFailed,
    /// A test passed after a failure.
    TestPassed,
    /// The agent is finishing the task.
    Stop,
}

/// One view that an event reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Look {
    /// Name of the view to query.
    pub view: &'static str,
    /// Whether the text of the event is a query for this view.
    pub takes_query: bool,
}

/// Host response to a hook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Fetch the listed views.
    Read(&'static [Look]),
    /// Show the supplied instruction to the agent.
    Say(&'static str),
}

const fn look(view: &'static str) -> Look {
    Look {
        view,
        takes_query: false,
    }
}

const PRIOR_BUGS: Look = Look {
    view: "debugging.prior_occurrences",
    takes_query: true,
};
const RULES: Look = look("decisions.preferences_for_scope");
const DECISIONS: Look = look("decisions.active_decisions");
const SERVICES: Look = look("infra_topology.service_neighborhood");
const CHANGES: Look = look("recent_changes.timeline");

const TEST_PASSED: &str = "You just turned a failing test green. If the bug and its fix are not \
    obvious, record them so that a later search finds them: `potpie record fix` with the symptoms, \
    their synonyms and the scope that a later question would use.";
const STOP: &str = "End of the task. Record what will still matter later: new preferences, \
    decisions and fixes. Look for the entity with `potpie graph search-entities` first, and write \
    each description for the question that should find it.";

impl Event {
    /// Supported hook events.
    pub const ALL: [Self; 6] = [
        Self::SessionStart,
        Self::PreEdit,
        Self::PreDeploy,
        Self::TestFailed,
        Self::TestPassed,
        Self::Stop,
    ];

    /// Returns the hook spelling for this event.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionStart => "session_start",
            Self::PreEdit => "pre_edit",
            Self::PreDeploy => "pre_deploy",
            Self::TestFailed => "test_failed",
            Self::TestPassed => "test_passed",
            Self::Stop => "stop",
        }
    }

    /// Dashes are as good as underscores.
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim().replace('-', "_");
        Self::ALL.into_iter().find(|event| event.as_str() == name)
    }

    /// Selects the views or instruction for the event.
    pub const fn action(self) -> Action {
        match self {
            Self::SessionStart => Action::Read(&[DECISIONS, RULES]),
            Self::PreEdit => Action::Read(&[RULES, PRIOR_BUGS]),
            Self::PreDeploy => Action::Read(&[SERVICES]),
            Self::TestFailed => Action::Read(&[PRIOR_BUGS, CHANGES]),
            Self::TestPassed => Action::Say(TEST_PASSED),
            Self::Stop => Action::Say(STOP),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_view_that_an_event_reads_exists() {
        for event in Event::ALL {
            assert_eq!(Event::parse(&event.as_str().replace('_', "-")), Some(event));
            if let Action::Read(looks) = event.action() {
                for look in looks {
                    assert!(crate::workbench::view("", look.view).is_ok(), "{look:?}");
                }
            }
        }
        assert_eq!(Event::parse("lunch"), None);
    }
}
