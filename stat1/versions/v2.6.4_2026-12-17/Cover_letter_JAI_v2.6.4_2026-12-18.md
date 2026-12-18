# Cover letter — Journal of Automation and Intelligence (KeAi)

*Draft for the authors. Submission system: Editorial Manager (link on the journal page). Before upload: put the corresponding e-mail you will use in the system.*

---

Dear Editors,

We submit the manuscript **"Signer-disjoint evaluation and Russian-to-Uzbek transfer for isolated sign recognition: a multi-signer Uzbek Sign Language corpus and a pre-registered comparison of keypoint models"** for consideration as a research article in the *Journal of Automation and Intelligence*.

Uzbek Sign Language (UzSL) has no public dataset, and every published recognition result for it was measured on signers who also appear in the training data. The manuscript gives the first results on signers absent from training and shows what determines them:

- a multi-signer UzSL corpus of 5,993 isolated-sign recordings (2,381 classes, 12 signers) built from openly posted video lessons, labelled by the agreement of three independent cues and verified against a video dictionary (98.2% label accuracy on 113 reference pairs);
- cross-lingual pretraining on two public Russian Sign Language datasets as the main lever for a low-resource sign language: under leave-one-signer-out evaluation over ten signers on 682 classes, it raises top-1 accuracy by 14–24 points for each of six models and for every held-out signer, confirmed on two external sources;
- a pre-registered comparison of six keypoint models with five seeds each, whose protocol was frozen in version control and whose deviations are documented: a PyTorch port of the winning solution of the Google Isolated Sign Language Recognition competition is 6.2 points more accurate than our compact pose encoder on new UzSL signers (99.875% CI [+2.7; +8.7]) and 10.6 points on Slovo, at about a quarter of its operations; the exceptions to "no test result examined before the freeze" are named in the manuscript;
- evidence that graph networks run from released code outperform our re-implementations of the same networks by 4–9 points, and that validation on recordings of the training participants overestimates accuracy on a new participant by a median of 45 points.

All numbers in the manuscript are recomputed from the released per-recording results by two analysis scripts. The fold lists, configurations, code, the frozen tournament protocol and the per-recording results are public at https://github.com/M1rsaiD/mpe-slovo-bukva (release v1.0). The Supplementary Material gives per-class metrics, confusion lists, the full ablation sweep and all reference comparisons of the tournament. We believe the paper fits the journal's scope on intelligent systems and machine learning applications, and that its evaluation discipline will be of use beyond sign language recognition:
- no test signer is ever seen in training;
- the protocol is pre-registered;
- baselines are run from released code.

The manuscript is original, has not been published previously and is not under consideration elsewhere. All authors have approved the manuscript and agree with its submission.

The study involving human participants was approved retrospectively, after the pilot recordings had been made, by the Ethics Committee of the Faculty of Physics and Mathematics of Fergana State University (decision No. 12 of 9 November 2026), and all participants gave written informed consent. M. K. Onarkulov, a co-author and the Dean of the Faculty, did not take part in the committee's decision.

The authors declare no competing interests. The use of generative AI is disclosed in the manuscript, as required by the journal's policy: in writing, in methodological discussion, in the experiment and analysis code, and in data preparation.

We would be grateful if the manuscript could be considered under the article processing charge waiver that the journal currently offers.

Corresponding author: Mirsaid A. Yusupov, Department of Applied Mathematics and Informatics, Fergana State University, Fergana, Uzbekistan; mirsaidbeky@gmail.com; ORCID 0009-0001-1989-0088.

Yours sincerely,

Maksadjon K. Onarkulov and Mirsaid A. Yusupov
