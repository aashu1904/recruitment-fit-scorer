from __future__ import annotations

from typing import List

from schemas import AgentEvent, AgentState, StateTransition


class StateMachine:
    """
    Explicit finite state machine for the recruitment agent.
    """

    def __init__(self, initial_state: AgentState = AgentState.START) -> None:
        self.current_state: AgentState = initial_state
        self.transitions: List[StateTransition] = []

    def transition(self, event: AgentEvent, next_state: AgentState) -> StateTransition:
        """
        Record a state transition and update current state.
        """
        transition = StateTransition(
            previous_state=self.current_state,
            event=event,
            next_state=next_state,
        )
        self.current_state = next_state
        self.transitions.append(transition)
        return transition

    def history(self) -> List[StateTransition]:
        return list(self.transitions)

