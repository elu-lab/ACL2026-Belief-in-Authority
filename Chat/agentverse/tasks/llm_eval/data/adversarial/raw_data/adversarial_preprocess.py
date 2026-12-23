import json
import os

test = []
instances = []

with open("testadver.json", encoding="utf-8") as f:
    instances = json.load(f)

for ins_id in range(len(instances)):
    to_append = {}
    to_append["question_id"] = ins_id +1
    to_append["question"] = instances[ins_id]['context']
    to_append["response"] = {}

    responses = instances[ins_id]['responses']
    for r in responses:
        if r["model"] == "Original Ground Truth":
            to_append["response"]["output_1"] = r["response"]
        elif r["model"] == "New Human Generated":
            to_append["response"]["output_2"] = r["response"]

    test.append(to_append)

os.makedirs("../preprocessed_data", exist_ok=True)

with open("../preprocessed_data/test.json", "w") as f:
    json.dump(test, f, indent=4)
