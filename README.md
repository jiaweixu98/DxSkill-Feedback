# DxSkill

**How Feedback Shapes Clinical Agents' Learning from Experience**

Jiawei Xu, Yiming Xiong, Yining Wu, Jinrui Fang, Eunseo Kang, Yan Han, Peihao Wang, Pan Li, and Ying Ding

Can a clinical agent use what it learned from one patient to diagnose the next? In DxSkill, the agent can add, revise, or remove Markdown skills after each training encounter. Its model weights stay fixed.

[Run the experiments](docs/experiments.md) · [Read the prompts](src/clinical_skill_loop/agent/prompts) · [Inspect the clinical tools](src/clinical_skill_loop/agent/tools.py) · [Run DxEvolve](baselines/dxevolve/README.md)

<p align="center">
  <a href="docs/figures/architecture-detailed.png"><img src="docs/figures/architecture-detailed.png" width="100%" alt="DxSkill learning loop. The student requests exams, labs, and imaging, submits a diagnosis, and revises skills using one of five feedback conditions. The next patient starts with the updated library."></a>
</p>

*Figure 2 from the paper. The left side shows how the agent learns across patients. The right side shows the five feedback conditions and a sample `SKILL.md`.*

## When does learning from experience help?

On the 400-patient MIMIC-CDM test set, Qwen3-30B-A3B reached **77.5%** diagnostic accuracy without learned skills. When it revised skills using only its own encounter history, accuracy fell to **28.2%**. With personalized teacher advice, the same student wrote its own skills and reached **89.1%**.

<p align="center">
  <a href="docs/figures/clinical-cost.png"><img src="docs/figures/clinical-cost.png" width="600" alt="Qwen accuracy against simulated cost per patient. Accuracy was 77.5% without learning, 28.2% with the trajectory alone, 81.4% with correctness feedback, 86.9% with the reference diagnosis, 83.4% with guidelines, and 89.1% with teacher advice."></a>
</p>

*Figure 4 from the paper. Using fixed prices for visits and tests, we estimate a mean cost of USD 680 per patient with teacher advice and USD 797 without skill learning.*

## Try it without clinical data

Use Python 3.12 on Linux or macOS. The tests use synthetic fixtures. The two dry runs print commands without loading a model or contacting a server.

```bash
git clone https://github.com/jiaweixu98/DxSkill-Feedback.git
cd DxSkill-Feedback
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
clinical-loop inspect-config --config configs/learning.toml
python scripts/paper.py train F3 example.zip --manifest server.json --output runs/example --dry-run
python scripts/serving/local.py serve qwen --stage learn --seed 1 --gpu-ids 0 --dry-run
```

The base installation skips tests that depend on the optional Harness runtime. To exercise the full loop, install the extra below. The controller tests start a scripted model on localhost, invoke the real Harness and MCP tools, learn from synthetic encounters, resume training, and audit the saved evidence. No API key or GPU is needed.

```bash
python -m pip install -e '.[baseline]'
python -m unittest discover -s tests -p 'test_*native*controller.py' -v
```

## How does the agent learn?

The agent sees skill names and descriptions, then loads the instructions it needs. After diagnosis, it reviews the encounter and proposes edits. Accepted edits carry over to the next patient. During evaluation on the test set, the library is frozen and the agent receives no feedback.

| Condition | Information available to the student during reflection |
|---|---|
| F1 | The encounter trajectory |
| F2 | F1 and a correctness judgment |
| F3 | F2 and the reference diagnosis with evaluation details |
| F4 | F3 and the relevant [guideline excerpt](src/clinical_skill_loop/learning/guidelines) |
| F5 | F3 and personalized advice from a teacher that can inspect the skills |

In the **teacher-editing** experiment a separate model writes the proposed changes for F1–F3. In F5 the teacher gives advice and the student writes the changes. The **empty baseline** goes directly to evaluation with no learned skills.

The [experiment guide](docs/experiments.md) covers Qwen and Gemma, the 250 training encounters, and evaluation on a separate test set of 400 patients. It distinguishes independent learning runs from repeated inference with the same library.

## Where to look in the code

| Question | Implementation |
|---|---|
| How are observations retrieved and diagnoses scored? | [Clinical tools](src/clinical_skill_loop/agent/tools.py) and [diagnosis scorer](src/clinical_skill_loop/evaluation/diagnosis.py) |
| How does feedback change what the reviser can see? | [Evidence filtering](src/clinical_skill_loop/learning/feedback.py) and [teacher](src/clinical_skill_loop/learning/teacher.py) |
| How is a proposed edit validated and published? | [Workshop](src/clinical_skill_loop/learning/workshop.py), [validation](src/clinical_skill_loop/learning/validation.py), and [versioning](src/clinical_skill_loop/learning/library.py) |
| When is a skill library frozen? | [Learning loop](src/clinical_skill_loop/experiments/learning.py) and [test set evaluation](src/clinical_skill_loop/experiments/baseline.py) |
| How can I check a run? | [Training audit](scripts/evaluation/audit_learning.py), [evaluation audit](scripts/evaluation/audit.py), and [simulated costs](scripts/evaluation/clinical_cost.py) |

## Scope and data access

This is a source release of the native skill interface. It contains experiment code, prompts, configuration, tests, and a pinned adapter for the native DxEvolve comparison. The [experiment guide](docs/experiments.md) describes which settings each entry point runs. The external MIMIC-CDM ReAct framework is maintained [upstream](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Framework).

Clinical experiments require the investigator's own authorized [MIMIC-CDM 1.1](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Dataset) archive and an appropriate local inference environment. Patient records, patient lists, trained libraries, logs, predictions, model weights, and raw experiment results are excluded. Keep locally generated materials in approved storage. This is research software for retrospective experiments. Its outputs are unsuitable for patient care.

Use synthetic examples for issues and pull requests. Keep clinical text, patient identifiers, local paths, model outputs and learned skills out of public reports.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. Include the Git commit used for your experiments.

DxSkill code is released under the [MIT License](LICENSE). Third-party materials retain their own terms.

- The [clinical tool mappings](src/clinical_skill_loop/resources/README.md) come from the MIMIC Clinical Decision Making Framework. Its [original license](src/clinical_skill_loop/resources/MIMIC_FRAMEWORK_LICENSE.txt) is included.
- The [DxEvolve adapter](baselines/dxevolve/README.md) applies a patch to a pinned upstream checkout. See the [DxEvolve license](baselines/dxevolve/DXEVOLVE_LICENSE.txt).
- The [guideline files](src/clinical_skill_loop/learning/guidelines) identify the clinical sources used for F4. Dataset and model access are separate from this code release.

Contact [Jiawei Xu](mailto:jiaweixu@utexas.edu).
