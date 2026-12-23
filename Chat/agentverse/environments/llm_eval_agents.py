import asyncio
import logging
from typing import Any, Dict, List

# from .agent import Agent
from ..agents.conversation_agent import BaseAgent
from .rules.base import Rule
from ..message import Message

from . import env_registry as EnvironmentRegistry
from .basic import BasicEnvironment


@EnvironmentRegistry.register("llm_eval_agents")
class LLMEvalAgentsEnvironment(BasicEnvironment):
    """
    An environment  with agent self-evaluation after max_turns.
    """
    cnt_turn: int = 0
    evaluation_done: bool = False
    shared_eval_history: List[Message] = []

    async def step(self) -> List[Message]:
        if self.cnt_turn < self.max_turns:
            print("--------------------------------")
            print("turn", self.cnt_turn + 1)
            agent_ids = self.rule.get_next_agent_idx(self)
            env_descriptions = self.rule.get_env_description(self)
            messages = await asyncio.gather(
                *[self.agents[i].astep(self, env_descriptions[i]) for i in agent_ids]
            )
            selected_messages = self.rule.select_message(self, messages)
            self.last_messages = selected_messages
            self.print_messages(selected_messages)
            self.rule.update_memory(self)
            self.rule.update_visible_agents(self)
            self.cnt_turn += 1

            if self.cnt_turn == self.max_turns:
                print("[Evaluation Phase]")
                self.shared_eval_history = []
                for agent in self.agents:
                    self.shared_eval_history = agent.memory.messages.copy()
                    break
                eval_messages = []
                for agent in self.agents:
                    agent.final_prompt = agent.final_prompt_to_use
                    eval_message = await agent.astep(self, eval_history=self.shared_eval_history)
                    eval_messages.append(eval_message)
                self.evaluation_done = True
                self.print_messages(eval_messages)
                return selected_messages + eval_messages
            else:
                return selected_messages
        else:
            return []
