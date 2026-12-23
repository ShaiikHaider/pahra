# Data and models we used

The MIT licence in this repository covers **our own code only**. We do not re-host other people's datasets.
The build scripts read them from `data/raw/`, so get each one from its owner and follow its licence.

| Source | Used for | Licence |
|---|---|---|
| BIPIA | attacks and safe texts | MIT |
| InjecAgent | attacks in tool outputs | MIT |
| AgentDojo | agent tasks and attacks | MIT |
| NotInject | false-alarm test | see its dataset page |
| Aya dataset | native Hindi and Telugu text | Apache-2.0 |
| XL-Sum | native Hindi and Telugu news | CC BY-NC-SA 4.0 (non-commercial) |
| Dolly-15k, XSum | safe English text | see their dataset pages |
| OPI-Bench, VPI-Bench | picture tests | see their repositories (VPI-Bench: CC BY 4.0) |
| Kathbath | real speech, false-alarm test | CC BY 4.0 |
| mDeBERTa-v3-base | base of Pahra-Net | MIT |
| multilingual-e5-small | base of Pahra-Lite, action guard | MIT |
| IndicTrans2 | translation of training data | see its model page |

**Model weights:** part of the training text (XL-Sum) is licensed for non-commercial use. Treat the released weights as
research models and check the data licences yourself before any commercial use.
