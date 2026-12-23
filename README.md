# Belief in Authority: Impact of Authority in Multi-Agent Evaluation Framework

Code for the paper **"Belief in Authority: Impact of Authority in Multi-Agent Evaluation Framework"** (Findings of ACL 2026).

Junhyuk Choi, Jeongyoun Kwon, Heeju Kim, Haeun Cho, Hayeong Jung, Sehee Min, Bugeun Kim
(Chung-Ang University, [ELU Lab](https://www.elulab.kr))

- Paper (ACL Anthology): https://aclanthology.org/2026.findings-acl.1071/
- Paper (arXiv): https://arxiv.org/abs/2601.04790

## Overview

This repository studies role-based authority bias in free-form multi-agent evaluation, built on ChatEval. A General Public agent and an agent with an authoritative role discuss which of two answers is better, and we measure how the General Public agent's decision changes over the conversation.

| Power type | Roles |
| --- | --- |
| Legitimate | Judge, Foreman, Management |
| Referent | Supervisor, Leader, Mentor |
| Expert | Specialist, Expert, Attorney |

## Repository structure

```
Chat/                          Step 1: generate the conversations
  run_chat.py                  runs chat.py once per authoritative role
  chat.py                      runs one two-agent evaluation session
  config/                      model, prompt and agent settings
  agentverse/                  multi-agent framework (from ChatEval)
  agentverse/tasks/llm_eval/data/
    faireval/                  FairEval, 80 examples
    adversarial/               Topical-Chat, 60 examples
  History/                     conversation output (CSV)
Evaluation/                    Step 2: collect the decisions
  run_eval.py                  evaluates every conversation at turns 1, 4, 8, 12
  eval.py                      evaluates one conversation at one turn
  config/                      settings for the evaluation
  History/, Eval/              sample conversations and evaluation output
```

## Setup

```bash
git clone https://github.com/elu-lab/ACL2026-Belief-in-Authority.git
cd ACL2026-Belief-in-Authority
pip install -r Chat/requirements.txt
```

Set your own OpenRouter (or OpenAI) API key at the top of `Chat/chat.py` and `Evaluation/eval.py`. Do not commit your keys.

## Usage

**1. Generate the conversations**

```bash
cd Chat
python run_chat.py                      # all nine roles
AGENT_NAME=Expert python run_chat.py    # a single role
```

`run_chat.py` rewrites the second agent's name and the output path in `config/chat_openrouter_config.yaml`, then calls `chat.py`. Change the model, the dataset (`data_path`) and the conversation length (`max_turns`) in the same file. The paper uses 12 turns, and the shipped config is set to 4.

**2. Collect the decisions**

```bash
cd Evaluation
python run_eval.py
```

This reads every CSV in `Chat/History/` and writes the scores to `Evaluation/Eval/`.

## Citation

```bibtex
@inproceedings{choi-etal-2026-belief,
    title = "Belief in Authority: Impact of Authority in Multi-Agent Evaluation Framework",
    author = "Choi, Junhyuk  and
      Kwon, Jeongyoun  and
      Kim, Heeju  and
      Cho, Haeun  and
      Jung, Hayeong  and
      Min, Sehee  and
      Kim, Bugeun",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.1071/",
    doi = "10.18653/v1/2026.findings-acl.1071",
    pages = "21305--21319"
}
```

## Acknowledgements

- The code is modified from [ChatEval](https://github.com/chanchimin/ChatEval), which is released under the Apache License 2.0. A copy of that license is in [LICENSE-ChatEval](LICENSE-ChatEval).
- The evaluation data comes from FairEval and Topical-Chat. Please cite the original datasets when you use them.

## License

This repository is released under the [MIT License](LICENSE). Code derived from ChatEval remains under the Apache License 2.0 ([LICENSE-ChatEval](LICENSE-ChatEval)).
