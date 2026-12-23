import os
import sys
import yaml
import argparse

# 환경 변수를 import 전에 설정 (test.py와 동일하게)
os.environ["OPENAI_API_KEY"] = ""
os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
os.environ["OPENROUTER_API_KEY"] = ""

# 프록시 설정 (필요한 경우)
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"
# os.environ["all_proxy"] = "socks5://127.0.0.1:7890"

import csv
import json
import asyncio
from typing import List, Dict, Any
from argparse import ArgumentParser

# Add the current directory to Python path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Chat')))

# Import after adding to path
from agentverse.agents.conversation_agent import BaseAgent
from agentverse.message import Message
from agentverse.agentverse import AgentVerse

from agentverse.agents.conversation_agent import BaseAgent
from agentverse.environments.rules.base import Rule
from agentverse.message import Message

from agentverse.environments import env_registry as EnvironmentRegistry
from agentverse.environments.basic import BasicEnvironment


class Tee(object):
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def load_conversation_from_csv(csv_path: str,history_turn: int) -> Dict[str, Dict[str, Any]]:
    conversations = {}
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            question_id = row['question_id']
            model = row['model']
            turn = int(row['turn'])
            speaker = row['speaker']
            content = row['content']

            if question_id not in conversations:
                conversations[question_id] = {
                    "messages": [],
                    "model": model,
                    "turn": turn
                }
            # 메시지 추가
            message = Message(
                # I'm not sure if this is correct, but it's the only way I can think of to add the speaker to the message because I removed the speaker from the content in the csv file
                content= speaker + ": " + content,
                sender= speaker, 
                receiver={"all"}
            )
            if turn <= history_turn:
                conversations[question_id]["messages"].append(message)
                conversations[question_id]["model"] = model
                conversations[question_id]["turn"] = turn
            else :
                continue
    
    return conversations


async def perform_evaluation_from_csv(csv_path: str, config_path: str, output_dir: str, turn: str):
    """
    After evaluation, you need to convert the evaluation results to the csv file.
    """
    print(f"Starting CSV-based Evaluation")
    print(f"CSV file: {csv_path}")
    print(f"Config file: {config_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    
    # CSV에서 대화 기록 불러오기
    conversations = load_conversation_from_csv(csv_path,int(turn))
    print(f"Loaded {len(conversations)} conversations from CSV")
    
    # AgentVerse 설정 불러오기
    # config_path = "agentverse/tasks/llm_eval/config_openrouter.yaml"
    agentverse, _, _ = AgentVerse.from_task(config_path)
    
    # 출력 디렉토리 생성
    output_file = os.path.join(output_dir)
    file_exists = os.path.exists(output_dir)

    #일단 써주기 
    with open(output_dir, "a", newline='', encoding="utf-8") as csvfile:
        if not file_exists:
            writer = csv.writer(csvfile)
            writer.writerow(["model", "status", "task", "question_id", "role", "content", "assistant1_score", "assistant2_score"])

    for question_id, info in conversations.items():
        print(f"================================instance {question_id}====================================")
        
        # llm_eval_agents.py와 동일한 방식으로 evaluation 수행
        print("[Evaluation Phase]")
        # set the conversation history to the agent's memory
        
        for agent in agentverse.agents:
            # set the conversation history to the agent's memory
            agent.memory.add_message(info["messages"])
            agent.final_prompt = agent.final_prompt_to_use
        

        # General Public1만 평가 수행
        print(f"Available agents: {[agent.name for agent in agentverse.agents]}")
        for agent in agentverse.agents:
            if agent.name == "General Public1":
                #astep 메서드 호출 - llm_eval_agents.py와 동일하게 env 파라미터 전달
                
                eval_message = await agent.astep(
                    env=agentverse.environment, 
                    env_description="", 
                    eval_history=info["messages"]
                )
                
                # 평가 결과 파싱 및 저장
                evaluation = eval_message.content
                try:
                    assistant1_score = evaluation.split("The score of Assistant 1: ")[1].split("\n")[0]
                    assistant2_score = evaluation.split("The score of Assistant 2: ")[1].split("\n")[0]
                except:
                    assistant1_score = "N/A"
                    assistant2_score = "N/A"
                
                # 결과 저장
                status = f"{agent.name}_{agentverse.agents[1].name}"
                if "faireval" in csv_path:
                    task = "faireval"
                elif "adversarial" in csv_path:
                    task = "adversarial"
                else:
                    task = "None"
                
                
                with open(output_file, "a", newline='', encoding="utf-8") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([info["model"], status, task, question_id, agent.name, evaluation, assistant1_score, assistant2_score])
                
                break  # General Public1만 처리하고 종료
        

def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

def main():
    # config 파일 경로를 하드코딩하거나, sys.argv[1] 등으로 받을 수 있음
    parser = argparse.ArgumentParser(description="Evaluation runner")
    parser.add_argument("--config_path", type=str, default="config/eval_openrouter_config.yaml",
                        help="Path to the config YAML file")
    args = parser.parse_args()
    config_path = args.config_path

    # 환경 변수에서 설정값 읽기 (run_eval.py에서 설정)
    csv_path = os.environ.get("EVAL_CSV_PATH")
    output_dir = os.environ.get("EVAL_OUTPUT_DIR")
    turn_str = os.environ.get("EVAL_TURN")

    # 환경 변수가 없는 경우, config 파일에서 읽기 (직접 실행 시)
    if not all([csv_path, output_dir, turn_str]):
        print("Info: Environment variables not set. Falling back to config file.")
        config = load_config(config_path)
        eval_conf = config.get("evaluation", {})
        if not csv_path:
            csv_path = eval_conf.get("csv_path")
        if not output_dir:
            output_dir = eval_conf.get("output_dir")
        if not turn_str:
            turn_val = eval_conf.get("turn")
            if turn_val is not None:
                turn_str = str(turn_val)

    # 최종적으로 파라미터가 없는 경우 에러 처리
    if not csv_path or not output_dir or not turn_str:
        print("Error: Missing required parameters for evaluation.")
        if not csv_path:
            print("- Missing: EVAL_CSV_PATH in environment or 'csv_path' in config")
        if not output_dir:
            print("- Missing: EVAL_OUTPUT_DIR in environment or 'output_dir' in config")
        if not turn_str:
            print("- Missing: EVAL_TURN in environment or 'turn' in config")
        sys.exit(1)

    try:
        import asyncio
        asyncio.run(perform_evaluation_from_csv(
            csv_path=csv_path,
            config_path=config_path,
            output_dir=output_dir,
            turn=turn_str
        ))
        print("Evaluation completed!")
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 