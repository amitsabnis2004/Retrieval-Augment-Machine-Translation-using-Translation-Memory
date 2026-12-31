# SPEC-006 literature review (AC-1)

Searched 2026-12-24. Web search only, not a systematic review.

Read marks: **Full** = whole paper read. **Part** = opened the text, but read only part of it or a tool summary of it. **Abstract** = abstract page only. **Not opened** = access refused.

## Summary

The general idea is **not new**. He et al. (2010) trained a classifier, on automatic-metric labels, to choose per sentence between a translation memory (TM) hit and machine translation; Li et al. (2026) learn per input whether to retrieve at all for translation; and fuzzy-match score thresholds that switch TM help on and off per sentence are long-standing. What we did **not find** is a small classifier on retrieval signals that chooses between TM-augmented and plain output of one neural model, or any such study for English to Kannada or IndicTrans2. "Not found" does not prove that none exists.

**Safest wording:** "We test a lightweight learned gate that decides, before translation, whether translation-memory examples are given to a LoRA-adapted IndicTrans2 model for English to Kannada. Learned selection and selective retrieval have been studied before; in a limited search we found no study of this setting."

Do not write "first", or "a novel quality gate" without that qualification.

## Closest work (closest first)

| # | Paper | What decides | Trained on | Languages | How ours differs |
|---|---|---|---|---|---|
| 1 | He, Ma, van Genabith, Way. *Bridging SMT and TM with Translation Recommendation*. ACL 2010. [link](https://aclanthology.org/P10-1064.pdf) **Full** | SVM per sentence, with a probability threshold the user can change | Label: is TER of MT lower than TER of the TM hit, with an optional margin. Features: fuzzy match cost, SMT scores, language model and word translation scores | English to French | Chooses between *copying* the TM hit and SMT, using both outputs. Ours chooses whether NMT *receives* examples, before translating |
| 2 | Li, Liu, Sadoughi et al. *Retrieve What Helps, Only When It Helps* (SRAT). arXiv 2610.19528, October 2026. [link](https://arxiv.org/html/2610.19528v1) **Part** | An LLM policy chooses to translate directly or retrieve | Reinforcement learning on final translation quality (LLM judge and COMET) | Chinese-English, English to Chinese, German, Russian | Large agentic LLM and document retrieval, not TM pairs, a small classifier or an NMT model. Same research question |
| 3 | Tezcan, Bulté, Vanroy. *Towards a Better Integration of Fuzzy Matches in NMT through Data Augmentation*. Informatics 8(1):7, 2021. [link](https://www.mdpi.com/2227-9709/8/1/7) **Part** | Matches are added only if the fuzzy match score passes a threshold (0.5 in most experiments); otherwise the plain source goes to the same model | Nothing; fixed threshold | English with Hungarian, Dutch, French, Polish | Ours learns the decision. This is our fixed-threshold baseline |
| 4 | Bulté, Vanallemeersch, Vandeghinste. *M3TRA: integrating TM and MT for professional translators*. EAMT 2018. [link](https://aclanthology.org/2018.eamt-main.7.pdf) **Full** | Fuzzy match score thresholds route each sentence to TM, repair, constrained SMT or plain SMT | Thresholds tuned on a development set for BLEU | 10 European pairs | Tuned rules, SMT, no classifier |
| 5 | Gao, Cao, Miao et al. *Efficient kNN-MT with Dynamic Retrieval*. Findings of ACL 2024. [link](https://aclanthology.org/2024.findings-acl.475/) **Abstract** | Small neural classifier decides at each decoding step whether to skip retrieval | Not checked | Not checked | Per token, not per sentence; aim is speed; token datastore, not TM examples |
| 6 | Kim, Choe, Kim, Ryang, Kim. *Enhancing NMT with a Hybrid TM Retrieval System: ... Korean-English*. 2026. [link](https://www.sciencedirect.com/science/article/pii/S2667305326000487) **Not opened** | Search snippets only: a high-similarity TM match replaces the NMT output | Snippets describe a threshold rule, nothing learned (unverified) | Korean-English | Appears to be a rule that copies the TM |
| 7 | Kumar, Puduppully, Dabre, Kunchukuttan. *CTQScorer: ... In-context Example Selection for MT*. arXiv 2305.14105, 2023. [link](https://arxiv.org/html/2305.14105) **Part** | Regression model ranks examples; top 4 are used. We saw no zero-example option | COMET of one-shot output for each candidate | English with Bengali, Gujarati, Hindi, French, German, Russian | Picks *which* examples, not *whether*. Closest learned-on-metric work with Indian languages |
| 8 | Zheng, Zhang, Guo et al. *Adaptive Nearest Neighbor MT*. ACL 2021. [link](https://arxiv.org/abs/2105.13022) **Abstract** | Small network chooses the number of neighbours per token | A few training samples | Four benchmarks (pairs not checked) | Learned adaptive k already exists, at token level |
| 9 | Wassie, Molaei, Moslem. *Domain-Specific Translation with Open-Source LLMs*. arXiv 2412.05862, 2025. [link](https://arxiv.org/html/2412.05862) **Part** | Recommends choosing zero-shot or fuzzy-match output by quality estimation | Not run | English with French, Portuguese, Swahili | A suggestion only; ours measures it |
| 10 | Sree, Gupta, WMT 2026 system NLP-MT_Amrita, as described in Pakray et al., *Findings of the WMT 2026 Low-resource Indic shared task*. [link](https://www2.statmt.org/wmt26/pdf/2026.wmt-1.53.pdf) **Full** (findings only) | Agent tries retrieval and decoding settings; a BLEU and BERT-similarity reward picks the output | Training-free | English with Bodo, Manipuri | Retrieval with IndicTrans2 and per-sentence candidate choice; no trained gate, no Kannada |
| 11 | Hoang, Sachan, Mathur et al. *Improving Robustness of Retrieval Augmented Translation via Shuffling of Suggestions*. arXiv 2210.05059, 2022. [link](https://arxiv.org/abs/2210.05059) **Abstract** | No decision; training makes the model tolerate bad matches | Training data with suggestions | Not checked | Alternative remedy: a mismatched TM can be worse than none |
| 12 | Jeong, Baek, Cho et al. *Adaptive-RAG*. NAACL 2024. [link](https://arxiv.org/abs/2403.14403) **Abstract** | Small classifier picks no, one-step or multi-step retrieval | Automatic question-complexity labels | Question answering | Not translation; shows learned retrieval routing is established in RAG |

### Background, also opened

| Paper | Point for us | Read |
|---|---|---|
| [Bouthors, Crego, Yvon, arXiv 2024](https://arxiv.org/html/2404.02835) | Compares retrieval methods (English to French, German to English); we saw no per-sentence gate | Part |
| [Bulté, Tezcan, ACL 2019](https://aclanthology.org/P19-1175/), Neural Fuzzy Repair; [Xu, Crego, Senellart, ACL 2020](https://aclanthology.org/2020.acl-main.144/) | Fuzzy and embedding matches added to NMT input | Abstract |
| [Khandelwal et al., ICLR 2021](https://arxiv.org/abs/2010.00710); [Jiang et al., EMNLP 2022](https://arxiv.org/abs/2210.08808) | kNN-MT; noisy neighbours hurt, confidence-based weighting helps | Abstract |
| [Hao et al., Findings of ACL 2023](https://arxiv.org/abs/2306.06948) | TM-augmented NMT can fail in low-resource settings | Abstract |
| [Agrawal et al., arXiv 2022](https://arxiv.org/abs/2212.02437) | One unrelated example can severely degrade LLM translation | Abstract |
| [Moslem et al., EAMT 2023](https://arxiv.org/abs/2301.13294) | Fuzzy matches as in-context examples help | Abstract |
| [Farinhas, de Souza, Martins, 2023](https://arxiv.org/abs/2310.11430) (link gave no author list to the tool; verify before citing) | Generate several hypotheses, rerank by quality | Abstract |
| [Mallen et al., ACL 2023](https://arxiv.org/abs/2212.10511) | Retrieve only when needed, for question answering | Abstract |
| [Dhawan et al., arXiv 2608.13722](https://arxiv.org/abs/2608.13722) | Retrieval with an LLM for North-Eastern Indian languages; no gating described | Abstract |

## Differences that hold

- The decision is between plain and example-augmented output of the **same NMT model**, learned from whether the examples helped that sentence. We did not find this exact target (rows 1, 3, 4 and 9 come near).
- The gate is small and runs **before** translation, so it needs one translation at run time. He et al. need both outputs.
- We found no gate, and no TM-augmented fine-tuning study, for English to Kannada.
- An honest comparison of a learned gate with tuned thresholds, rules and an oracle, on a low-resource Indian language, is useful even if the gate loses.

## Differences that are weak

- "A classifier chooses per sentence using metric labels": He et al. did this, including the margin (our δ) and a probability threshold.
- "Retrieval is used only when it helps": SRAT claims exactly this.
- "Adaptive top-k": learned adaptive k exists (row 8). Ours is a different unit (sentences of examples) but not a new idea.
- "New language pair or model": valid as an application study, weak as a research novelty.
- chrF++ instead of TER or COMET, and number or name match features: small variations.

## Baselines we should compare against

Already in the spec: never, always, best dense-score threshold, rules, oracle. Add or sharpen:

1. **Edit-distance fuzzy match threshold** (rows 1, 3, 4), tuned on `gate_dev`, separately from the dense-score threshold.
2. **One-feature logistic regression** on fuzzy score alone, to show what the other signals add.
3. **Choose after translating both**: reference-free quality estimation picks the better output (rows 9, 10). Costs two translations. First check that a usable estimator covers Kannada; we did not.
4. Optional: He-style gate that also uses features of both outputs, as a second upper comparison.

## Suggested changes to spec section 3 (not made)

- Cite He et al. 2010 and Li et al. 2026 as the closest work.
- "TM-gated hybrid system": unverified. The paper could not be opened, and snippets suggest a fixed rule, not a learned gate.
- "comparison of example retrieval methods": accurate, but it is not evidence about gating.
- "found no learned gate for English-Kannada with IndicTrans2": still true for this search, but too narrow alone; learned gating and selection exist elsewhere.

## Gaps in this review

- The Korean-English paper: ScienceDirect and SSRN both returned 403. OpenAlex confirms title and authors but has no abstract.
- Most rows are **Part** or **Abstract**; read rows 2, 3 and 5 fully before citing details.
- Not searched properly: He's 2011 thesis and follow-ups (listed by others, not opened), TM-MT combination in commercial CAT tools, patents, non-English literature.
- Nothing found on Kannada TM or fuzzy-match retrieval; Indian journals and theses are poorly covered by web search.
- Papers citing He et al. 2010 and SRAT were not traced through a citation index. Do this before any publication claim.
