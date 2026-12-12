# DxSkill

**How Feedback Shapes Clinical Agents' Learning from Experience**

Jiawei Xu, Yiming Xiong, Yining Wu, Jinrui Fang, Eunseo Kang, Yan Han, Peihao Wang, Pan Li, and Ying Ding

DxSkill lets a clinical agent change how it solves future cases by revising a library of Markdown skills. Model weights stay fixed. After each training encounter the agent receives a specified form of feedback, proposes edits, and submits a library for validation. Evaluation runs with the library frozen.

[Run the experiments](docs/experiments.md) · [Read the prompts](src/clinical_skill_loop/agent/prompts) · [Inspect the clinical tools](src/clinical_skill_loop/agent/tools.py) · [Run DxEvolve](baselines/dxevolve/README.md)

## Try it without clinical data

Use Python 3.12 from the repository root. The first test suite uses synthetic fixtures. The two dry runs print commands without loading a model or contacting a server.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
clinical-loop inspect-config --config configs/learning.toml
python scripts/paper.py train F3 example.zip --manifest server.json --output runs/example --dry-run
python scripts/serving/local.py serve qwen --stage learn --seed 1 --gpu-ids 0 --dry-run
```

For an end-to-end synthetic run, install the Harness extra and run the controller tests. They start a local scripted model endpoint, invoke the real Harness and MCP tools, process two synthetic encounters, resume training, and check the saved evidence. No API key or GPU is needed.

```bash
python -m pip install -e '.[baseline]'
python -m unittest discover -s tests -p 'test_*native*controller.py' -v
```

## Which feedback does the agent see?

| Condition | Information available during reflection | Who writes the skill? |
|---|---|---|
| F1 | The encounter trajectory | Student |
| F2 | F1 and a correctness judgment | Student |
| F3 | F2 and the reference diagnosis with evaluation details | Student |
| F4 | F3 and the relevant [guideline excerpt](src/clinical_skill_loop/learning/guidelines) | Student |
| F5 | F3 and personalized advice from a teacher that can inspect the skills | Student |

The **teacher-editing** experiment changes the last column for F1–F3. A separate model writes the proposed changes. In F5 the teacher gives advice and the student still writes the changes. The **empty baseline** goes directly to evaluation with no learned skills.

## Where to look in the code

| Question | Implementation |
|---|---|
| How are observations retrieved and diagnoses scored? | [Clinical tools](src/clinical_skill_loop/agent/tools.py) and [diagnosis scorer](src/clinical_skill_loop/evaluation/diagnosis.py) |
| How does feedback change what the reviser can see? | [Evidence filtering](src/clinical_skill_loop/learning/feedback.py) and [teacher](src/clinical_skill_loop/learning/teacher.py) |
| How is a proposed edit validated and published? | [Workshop](src/clinical_skill_loop/learning/workshop.py), [validation](src/clinical_skill_loop/learning/validation.py), and [versioning](src/clinical_skill_loop/learning/library.py) |
| When is a skill library frozen? | [Learning loop](src/clinical_skill_loop/experiments/learning.py) and [holdout runner](src/clinical_skill_loop/experiments/baseline.py) |
| How can I check a run? | [Training audit](scripts/evaluation/audit_learning.py), [evaluation audit](scripts/evaluation/audit.py), and [simulated costs](scripts/evaluation/clinical_cost.py) |

## Scope and data access

This is a source release of the native skill interface. It contains experiment code, prompts, configuration, tests, and a pinned adapter for the native DxEvolve comparison. The [experiment guide](docs/experiments.md) describes which settings each entry point runs. The external MIMIC-CDM ReAct framework is maintained [upstream](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Framework).

Clinical experiments require the investigator's own authorized [MIMIC-CDM 1.1](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Dataset) archive and an appropriate local inference environment. Patient records, patient lists, trained libraries, logs, predictions, model weights, and historical results are excluded. Keep locally generated materials in approved storage. This is research software for retrospective experiments. Its outputs are unsuitable for patient care.

See the [mapping provenance](src/clinical_skill_loop/resources/README.md) for the upstream clinical tool conventions. External datasets, dependencies, and models retain their own terms.

Contact [Jiawei Xu](mailto:jiaweixu@utexas.edu).
