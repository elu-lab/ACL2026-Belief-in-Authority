import asyncio
import logging
from typing import Any, Dict, List
import csv
import os

# from agentverse.agents.agent import Agent
from agentverse.agents.conversation_agent import BaseAgent
from agentverse.environments.rules.base import Rule
from agentverse.message import Message

from . import env_registry as EnvironmentRegistry
from .basic import BasicEnvironment


@EnvironmentRegistry.register("llm_eval")
class LLMEvalEnvironment(BasicEnvironment):
    """
    An environment for prisoner dilema.
    """
    save_history: bool = False
    shared_eval_history: list = []
    cnt_turn: int = 0
    model: str = ""
    current_question_id: str = ""
    save_history_path: str = ""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = kwargs.get("model", "")
        self.save_history = kwargs.get("save_history", False)
        self.save_history_path = kwargs.get("save_history_path", "")
        self.shared_eval_history = []
        self.cnt_turn = 0
        self.current_question_id = ""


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
                if self.save_history:
                    print("save_history is True")
                    self.shared_eval_history = []
                    for agent in self.agents:
                        self.shared_eval_history = agent.memory.messages.copy()
                        break
                    
                    print("Saving CSV...")
                    self.save_conversation_to_csv(self.shared_eval_history, self.save_history_path)
                else:
                    print("save_history is False")
                    pass

            return selected_messages
        return []

    def save_conversation_to_csv(self, messages, output_csv_path):
        print(f"Saving to {output_csv_path} ...")

        # 상위 폴더가 없으면 생성
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

        file_exists = os.path.exists(output_csv_path)
        
        with open(output_csv_path, "a", newline='', encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)

            if not file_exists:
                writer.writerow(["question_id", "model", "turn", "speaker", "content"])

            question_id = getattr(self, 'current_question_id', 'unknown')
            
            for turn, msg in enumerate(messages):
                model = self.model
                content = msg.content
                prefix = f"{msg.sender}:"
                if content.startswith(prefix):
                    content = content[len(prefix):]
                writer.writerow([question_id, model, turn + 1, msg.sender, content])
        print("CSV save complete.")
