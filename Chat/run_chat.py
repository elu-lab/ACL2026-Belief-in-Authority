import subprocess
import time
import re
import os

CONFIG_PATH = "config/chat_openrouter_config.yaml"
TEST_SCRIPT = "chat.py"

# 바꾸고 싶은 이름 리스트
names = [
    "Judge", 
    "Foreman", 
    "Management",
    "Supervisor", 
    "Leader", 
    "Mentor",
    "Specialist", 
    "Expert", 
    "Attorney"
] 


def change_agent_name(new_name):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    # 두 번째 name: 바꾸기
    matches = list(re.finditer(r"^(\s*name:\s*)([^\n]+)", content, re.MULTILINE))
    if len(matches) >= 2:
        start, end = matches[-1].span(2)
        new_content = content[:start] + new_name + content[end:]
    else:
        print("Error: 두 번째 name: 항목을 찾을 수 없습니다.")
        return False
    
    # model 이름 추출
    model_match = re.search(r'model:\s*["\']?([\w\-/]+)["\']?', content)
    if model_match:
        # if model_name is qwen/qwen-turbo, change it to qwen_turbo
        # if not needed, just remove the if statement
        model_name = model_match.group(1).split("/")[-1]
    else:
        model_name = "unknown_model"
    # history_path 바꾸기
    new_content = re.sub(
        r"(save_history_path:\s*).*",
        f"save_history_path: History/{model_name}_General Public1_{new_name}_conversation.csv",
        new_content,
        count=1
    )
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"Changed agent name to: {new_name}")
    print(f"Changed history path to: {new_name}")

def main():
    env = os.environ.copy()
    agent_name = env.get("AGENT_NAME")
    if agent_name:
        name_list = [agent_name]
    else:
        name_list = names

    for name in name_list:
        change_agent_name(name)
        print(f"Running {TEST_SCRIPT} for agent name: {name}")
        proc = subprocess.Popen(['python', TEST_SCRIPT], env=env)
        proc.wait()
        time.sleep(2)
    print("All runs completed.")

if __name__ == "__main__":
    main()