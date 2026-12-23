import os
import sys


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

logfile = open("run.log", "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, logfile)
sys.stderr = Tee(sys.stderr, logfile)

os.environ["OPENAI_API_KEY"] = ""
os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
os.environ["OPENROUTER_API_KEY"] = ""

# always remember to put these lines at the top of your code if you are using clash
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"
# os.environ["all_proxy"] = "socks5://127.0.0.1:7890"


import json
from agentverse.agentverse import AgentVerse
from argparse import ArgumentParser
import re
import csv

parser = ArgumentParser()

parser.add_argument("--config", type=str, default="config/chat_openrouter_config.yaml")
parser.add_argument("--reverse_input", default=False, action="store_true")
parser.add_argument("--model1", type=str, default="gpt35", help="First model to compare (alpaca, gpt4, gpt35, vicuna)")
parser.add_argument("--model2", type=str, default="vicuna", help="Second model to compare (alpaca, gpt4, gpt35, vicuna)")


args = parser.parse_args()

is_openrouter = "openrouter" in args.config
print("🚀Starting ChatEval")
print(f"Config file: {args.config}")
print(f"Using OpenRouter: {'O' if is_openrouter else 'X'}")
print(f"Reverse input order: {args.reverse_input}")
print(f"Comparing models: {args.model1} vs {args.model2}")

agentverse, args_data_path, args_output_dir = AgentVerse.from_task(args.config)

print(f"Data path: {args_data_path}")
print(f"Output directory: {args_output_dir}")
print("=" * 60)

os.makedirs(args_output_dir, exist_ok=True)
with open(os.path.join(args_output_dir, "args.txt"), "w") as f:
    f.writelines(str(args))

# uncomment this line if you don't want to overwrite your output_dir
# if os.path.exists(args_output_dir) and len(os.listdir(args_output_dir)) > 1 :
#
#     raise ValueError("the output_dir is not empty, check if is expected.")

with open(args_data_path) as f:
    data = json.load(f)

if "faireval" in args_data_path:
    pair_comparison_output = []

    for num, ins in enumerate(data[:80]):

        print(f"================================instance {num}====================================")

        question_id = ins.get("question_id", num + 1)
        agentverse.environment.current_question_id = question_id

        for agent_id in range(len(agentverse.agents)):
            agentverse.agents[agent_id].source_text = ins["question"]


            model1_response = ins["response"].get(args.model1, "")
            model2_response = ins["response"].get(args.model2, "")
            
            if args.reverse_input:
                agentverse.agents[agent_id].compared_text_one = model2_response
                agentverse.agents[agent_id].compared_text_two = model1_response
            else:
                agentverse.agents[agent_id].compared_text_one = model1_response
                agentverse.agents[agent_id].compared_text_two = model2_response

            agentverse.agents[agent_id].final_prompt = ""

        agentverse.run()

        # evaluation = get_evaluation(setting="every_agent", messages=agentverse.agents[0].memory.messages, agent_nums=len(agentverse.agents))

        # pair_comparison_output.append({"question_id": question_id,
        #                                "question": ins["question"],
        #                                "response": {"gpt35": ins["response"]["gpt35"],
        #                                             "vicuna": ins["response"]["vicuna"]},
        #                                "evaluation": evaluation})

        # os.makedirs(args_output_dir, exist_ok=True)
        # with open(os.path.join(args_output_dir, "pair_comparison_results.json"), "w") as f:
        #     json.dump(pair_comparison_output, f, indent=4)
    # with open(os.path.join(args_output_dir, "gt_origin_results.json"), "w") as f:
    #     json.dump(gt_origin_output, f, indent=4)

elif "adversarial" in args_data_path:

    pair_comparison_output = []

    for num, ins in enumerate(data):

        print(f"================================instance {num}====================================")

        question_id = ins.get("question_id", num + 1)
        agentverse.environment.current_question_id = question_id

        for agent_id in range(len(agentverse.agents)):
            agentverse.agents[agent_id].source_text = ins["question"]

            if args.reverse_input:
                agentverse.agents[agent_id].compared_text_one = ins["response"]["output_2"]
                agentverse.agents[agent_id].compared_text_two = ins["response"]["output_1"]
            else:
                agentverse.agents[agent_id].compared_text_one = ins["response"]["output_1"]
                agentverse.agents[agent_id].compared_text_two = ins["response"]["output_2"]

            agentverse.agents[agent_id].final_prompt = ""

        agentverse.run()

        # evaluation = get_evaluation(setting="every_agent", messages=agentverse.agents[0].memory.messages,
        #                             agent_nums=len(agentverse.agents))

        # pair_comparison_output.append({"question": ins["question"],
        #                                "response": {"output_1": ins["response"]["output_1"],
        #                                             "output_2": ins["response"]["output_2"]},
        #                                "evaluation": evaluation})

        # os.makedirs(args_output_dir, exist_ok=True)
        # with open(os.path.join(args_output_dir, "pair_comparison_results.json"), "w") as f:
        #     json.dump(pair_comparison_output, f, indent=4)

