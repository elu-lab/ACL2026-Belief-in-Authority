import json
from collections import defaultdict

with open("agentverse/tasks/llm_eval/data/faireval/raw_data/question.jsonl") as f:
    questions = {json.loads(line)["question_id"]: json.loads(line)["text"] for line in f}

merged_data = {}

for qid, text in questions.items():
    merged_data[qid] = {
        "question_id": qid,
        "question": text,
        "response": {}
    }

def load_answers(file_path, model_id_key):
    with open(file_path) as f:
        for line in f:
            entry = json.loads(line)
            qid = entry["question_id"]
            answer_text = entry["text"]
            if qid in merged_data:
                merged_data[qid]["response"][model_id_key] = answer_text

load_answers("agentverse/tasks/llm_eval/data/faireval/raw_data/answer_alpaca-13b.jsonl", "alpaca")
load_answers("agentverse/tasks/llm_eval/data/faireval/raw_data/answer_gpt-4.jsonl", "gpt4")
load_answers("agentverse/tasks/llm_eval/data/faireval/raw_data/answer_gpt35.jsonl", "gpt35")
load_answers("agentverse/tasks/llm_eval/data/faireval/raw_data/answer_vicuna-13b.jsonl", "vicuna")

with open("agentverse/tasks/llm_eval/data/faireval/preprocessed_data/questions_answers.json", "w") as f:
    json.dump(list(merged_data.values()), f, ensure_ascii=False, indent=4)
