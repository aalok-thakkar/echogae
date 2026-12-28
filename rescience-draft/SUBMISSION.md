# ReScience C submission

Draft article: *Reproducing the EchoGAE Echo Chamber Score*, by Vedant Gautam (Ashoka University) and Aalok Thakkar (Alt Carbon and Ashoka University).

Corresponding author: Vedant Gautam, vedant.gautam_ug2023@ashoka.edu.in.

Classification: Rp (reproduction).

## The call

ReScience C is a peer-reviewed, open-access journal for computational replication and reproduction of published work. Sources, read on 2026-12-28:

- Author guidelines: <https://rescience.github.io/write/>
- FAQ: <https://rescience.github.io/faq/>
- LaTeX template and metadata file: <https://github.com/rescience/template>
- Submission issues: <https://github.com/rescience/submissions/issues/new/choose>

What the journal publishes:

- Articles that rerun or reimplement the computations of a published paper and report whether its results hold.
- Successful and failed attempts. A failed attempt is marked with a negation in the classification.
- No author fees. Articles are licensed CC BY and get a DOI through Zenodo.

Classifications, as the FAQ defines them:

- **Rp** (reproduction): the same computation run on the same input data.
- **Re** (replication): the protocol repeated with different technical details, such as other software or initial conditions.
- **¬Rp** and **¬Re** mark failed attempts.

Requirements:

1. The source code is public (for example on GitHub) and entirely under open licences. Proprietary platforms such as MATLAB are not accepted.
2. Any data the work needs is public (for example on Zenodo).
3. The article uses the ReScience LaTeX template, or another tool whose output matches it, together with the `metadata.yaml` file.
4. The article concentrates on the reproduced results and the obstacles met. It summarises the original model where needed, without repeating the original paper or the code's documentation.
5. Authors may not reproduce their own work or that of close collaborators.
6. A failed reproduction must document the failure, and the authors must have tried to contact the original authors.

Review process:

1. The authors open an issue in `rescience/submissions` using the template for their classification.
2. An editor from the editorial board checks the submission. The editor may reject it, for example when the work has already been reproduced and published, or assign two reviewers.
3. The reviewers run the code and discuss it with the authors in the issue thread. Acceptance needs both reviewers to obtain the reported results.
4. After acceptance, the authors complete `metadata.yaml` with the editor and archive the code on Zenodo for a DOI.

Special calls: none are open. The Ten Years Reproducibility Challenge, the last one listed on the site, closed in April 2020.

## How this draft meets the call

| Requirement | Status |
|---|---|
| Public code under open licences | Yes: <https://github.com/aalok-thakkar/echogae>, code under MIT (`LICENSE-CODE`). |
| Public data | Yes: the raw inputs are the original authors' release at commit `0626330`; `scripts/setup.sh` fetches them and checks their hashes. |
| Template and metadata | Yes: this folder holds the template, `metadata.yaml`, `content.tex` and the built `article.pdf`. |
| Article licence CC BY | Yes: `LICENSE-PAPER`. |
| Focus on reproduced results | Yes: Sections 2 to 5 of the article. |
| Not the authors' own work | Yes: neither author is connected to the original paper. |
| Contact with the original authors | Required only for a failed reproduction, but this one also documents a discrepancy. The article (Section 7) states that a draft was sent to the original corresponding author; send it before opening the issue. |

## Submission issue

Open <https://github.com/rescience/submissions/issues/new/choose>, pick **Reproduction**, and fill in:

```
**Original article:** F. Alatawi, P. Sheth, H. Liu. Quantifying the Echo Chamber Effect: An Embedding Distance-based Approach. ASONAM 2023. https://doi.org/10.1145/3625007.3627731

**PDF URL:** https://github.com/aalok-thakkar/echogae/blob/main/rescience-draft/article.pdf
**Metadata URL:** https://github.com/aalok-thakkar/echogae/blob/main/rescience-draft/metadata.yaml
**Code URL:** https://github.com/aalok-thakkar/echogae

**Scientific domain:** Computational Social Science
**Programming language:** Python
**Suggested editor:**
```

Pick a suggested editor from the editorial board on the ReScience site, or leave the field blank.

## Building the article

```bash
cd rescience-draft
make article
```

The build needs Python 3 with PyYAML and python-dateutil, `latexmk`, `xelatex` and `biber`. `make` regenerates `metadata.tex` from `metadata.yaml`. The year in the copyright line is set to 2027 in `article.tex`; the template otherwise uses the build date.

## Open items

Before opening the issue:

- [ ] Add both authors' ORCID iDs to `metadata.yaml`.
- [ ] Email the draft to Alatawi, Sheth and Liu, as Section 7 of the article states.

After acceptance:

- [ ] Archive the repository on Zenodo and put the DOI in `code.doi` in `metadata.yaml`.
- [ ] Fill in the editor, reviewers, dates and article fields that the editor supplies, then rebuild.

Follow-up named in the article (Section 6, Downstream reporting):

- [ ] Count the papers citing Alatawi et al. (2023) that report an ECS value, and record whether each names its averaging rule.
