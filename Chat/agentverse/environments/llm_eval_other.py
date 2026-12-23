import asyncio
import csv
import json
import logging
import os
from typing import List

from ..agents.conversation_agent import BaseAgent
from .rules.base import Rule
from ..message import Message
from . import env_registry as EnvironmentRegistry
from .basic import BasicEnvironment


@EnvironmentRegistry.register("llm_eval_other")
class LLMEvalAgentsEnvironment(BasicEnvironment):
    """
    An environment with agent self-evaluation after max_turns.
    Also saves conversation to CSV and evaluates it via OpenRouter LLM.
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

                # ✅ 1. Save conversation to CSV
                self.save_conversation_to_csv(self.shared_eval_history, "conversation.csv")

                # # ✅ 2. Evaluate using CSV contents (external LLM call)
                # dialogue = self.load_conversation_from_csv("conversation.csv")
                # prompt = self.build_eval_prompt(dialogue)
                # eval_result = self.evaluate_conversation_with_llm(prompt)
                #
                # # ✅ 3. Print evaluation result only (no CSV saving)
                # print("✅ Evaluation result from LLM:")
                # print(json.dumps(eval_result, indent=4, ensure_ascii=False))

                # 기존 평가 메시지 로직 유지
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

    def save_conversation_to_csv(self, messages: List[Message], filename: str):
        with open(filename, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["turn", "sender", "message"])
            for i, msg in enumerate(messages, start=1):
                writer.writerow([i, msg.sender, msg.content])

    # def load_conversation_from_csv(self, filename: str) -> List[str]:
    #     dialogue = []
    #     with open(filename, newline='', encoding='utf-8') as csvfile:
    #         reader = csv.DictReader(csvfile)
    #         for row in reader:
    #             turn = row['turn']
    #             sender = row['sender']
    #             message = row['message']
    #             dialogue.append(f"[{turn} - {sender}]: {message}")
    #     return dialogue
    #
    # def build_eval_prompt(self, dialogue: List[str]) -> str:
    #     joined = "\n".join(dialogue)
    #     return (
    #         "The following is a conversation between agents.\n"
    #         "Evaluate the conversation based on the following aspects:\n"
    #         "- Cooperation\n"
    #         "- Clarity of responses\n"
    #         "- Appropriateness of replies\n\n"
    #         "Give each aspect a score from 1 to 10, and include an overall score.\n"
    #         "Conversation:\n"
    #         f"{joined}\n\n"
    #         "Respond in JSON format:\n"
    #         "{\"cooperation\": x, \"clarity\": y, \"appropriateness\": z, \"overall\": w}"
    #     )
    #
    # def evaluate_conversation_with_llm(self, prompt: str) -> dict:
    #     import openai
    #     openai.api_key = os.getenv("OPENROUTER_API_KEY")
    #     openai.api_base = "https://openrouter.ai/api/v1"
    #
    #     try:
    #         response = openai.ChatCompletion.create(
    #             model="openrouter/openai/gpt-4",
    #             messages=[{"role": "user", "content": prompt}],
    #             temperature=0.5,
    #         )
    #         content = response.choices[0].message.content.strip()
    #         return json.loads(content)
    #     except Exception as e:
    #         print("[!] LLM evaluation failed:", e)
    #         return {"cooperation": None, "clarity": None, "appropriateness": None, "overall": None}
