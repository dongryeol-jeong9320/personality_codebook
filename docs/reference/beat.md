# BEAT: A Large-Scale Semantic and Emotional Multi-Modal Dataset for Conversational Gestures Synthesis

Haiyang Liu¹, Zihao Zhu², Naoya Iwamoto³, Yichen Peng⁴, Zhengqing Li³, You Zhou³, Elif Bozkurt⁵, Bo Zheng³

¹The University of Tokyo.
²Keio University.
²Digital Human Lab, Huawei Technologies Japan K.K.
⁴Japan Advanced Institute of Science and Technology.
⁵Huawei Turkey R&D Center.

sadness, contempt, neutral, fear, surprise, disgust, happiness, anger

**Fig. 1. Overview.** BEAT is a large-scale, multi-modal mo-cap human gestures dataset with semantic, emotional annotations, diverse speakers and multiple languages.

## Abstract

Achieving realistic, vivid, and human-like synthesized conversational gestures conditioned on multi-modal data is still an unsolved problem due to the lack of available datasets, models and standard evaluation metrics. To address this, we build Body-Expression-Audio-Text dataset, BEAT, which has i) 76 hours, high-quality, multi-modal data captured from 30 speakers talking with eight different emotions and in four different languages, ii) 32 millions frame-level emotion and semantic relevance annotations. Our statistical analysis on BEAT demonstrates the correlation of conversational gestures with facial expressions, emotions, and semantics, in addition to the known correlation with audio, text, and speaker identity. Based on this observation, we propose a baseline model, Cascaded Motion Network (CaMN), which consists of above six modalities modeled in a cascaded architecture for gesture synthesis. To evaluate the semantic relevancy, we introduce a metric, Semantic Relevance Gesture Recall (SRGR). Qualitative and quantitative experiments demonstrate metrics' validness, ground truth data quality, and baseline's state-of-the-art performance. To the best of our knowledge, BEAT is the largest motion capture dataset for investigating human gestures, which may contribute to a number of different research fields, including controllable gesture synthesis, cross-modality analysis, and emotional gesture recognition. The data, code and model are available on https://pantomatrix.github.io/BEAT/.

> arXiv:2203.05297v5 [cs.CV] 20 Sep 2022

---

## 1. Introduction

Synthesizing conversational gestures can be helpful for animation, entertainment, education and virtual reality applications. To accomplish this, the complex relationship between speech, facial expressions, emotions, speaker identity and semantic meaning of gestures has to be carefully considered in the design of the gesture synthesis models.

While synthesizing conversational gestures based on audio [33,53,21] or text [54,8,5,3] has been widely studied, synthesizing realistic, vivid, human-like conversational gestures is still unsolved and challenging for several reasons. i) **Quality and scale of the dataset.** Previously proposed methods [53,33] were trained on limited mo-cap datasets [47,18] or on pseudo-label [21,53,22] datasets (cf. Table 1), which results in limited generalization capability and lack of robustness. ii) **Rich and paired multi-modal data.** Previous works adopted one or two modalities [21,54,53] to synthesize gestures and reported that conversational gestures are determined by multiple modalities together. However, due to the lack of paired multi-modal data, the analysis of other modalities, e.g., facial expression, for gesture synthesis is still missing. iii) **Speaker style disentanglement.** All available datasets, as shown in Table 1, either have only a single speaker [18], or many speakers but different speakers talk about different topics [22,53,21]. Speaker-specific styles were not much investigated in previous studies due to the lack of data. iv) **Emotion annotation.** Existing work [7] analyzes the emotion-conditioned gestures by extracting implicit sentiment features from texts. Due to the unlabeled, limited emotion categories in the dataset [53], it cannot cover enough emotion in daily conversations. v) **Semantic relevance.** Due to the lack of semantic relevance annotation, only a few works [32,53] analyze the correlation between generated gestures and semantics though listing subjective visualization examples. It will enable synthesizing context-related meaningful gestures if existing semantic labels of gestures. In conclusion, the absence of a large-scale, high-quality multi-modal dataset with semantic and emotional annotation is the main obstacle to synthesizing human-like conversational gestures.

There are two design choices for collecting unlabeled multi-modal data, i) the pseudo-label approach [21,53,22], i.e., extracting conversational gestures, facial landmark from in-the-wild videos using 3D pose estimation algorithms [12] and ii) the motion capture approach [18], i.e., recording the data of speakers through predefined themes or texts. In contrast to the pseudo-labeling approach, which allows for low-cost, semi-automated access to large-scale training data, e.g., 97h [53], motion-captured data requires a higher cost and more manual work resulting in smaller dataset sizes, e.g., 4h [18]. However, Due to the motion capture can be strictly controlled and designed in advance, it is able to ensure the quality and diversity of the data, e.g., eight different emotions of the same speaker, and different gestures of 30 speakers talking in the same sentences. Besides, high-quality motion capture data are indispensable to evaluate the effectiveness of pseudo-label training.

Based on the above analysis, to address these data-related problems, we built a mo-cap dataset BEAT containing semantic and eight different emotional annotations (cf. Figure 1), from 30 speakers in four modalities of Body-Expression-Audio-Text, annotated in total of 30M frames. The motion capture environment is strictly controlled to ensure quality and diversity, with 76 hours and more than 2500 topic-segmented sequences. Speakers with different language mastery provided data in three other languages at different durations and in pairs. The ratio of actors/actresses, range of phonemes, and variety of languages are carefully designed to cover natural language characteristics. For emotional gestures, feedback on the speakers' expressions was provided by professional instructors during the recording process and re-recorded in case of non-expressive gesturing to ensure the expressiveness and quality of the entire dataset. After statistical analysis on BEAT, we observed the correlation of conversational gestures with facial expressions, emotions, and semantics, in addition to the known correlation with audio, text, and speaker identity.

**Table 1. Comparison of Datasets.** We compare with all 3D conversational gesture and face datasets. "#", "LM" and "BSW" indicate the number, landmark and blendshape weight, respectively. best and second are highlighted. Our dataset is the largest mocap dataset with multi-modal data and annotations.

| dataset       | Quality      | #body | #hand | face     | audio   | text | #speaker | #emo | sem | #seq | dura |
|---------------|--------------|-------|-------|----------|---------|------|----------|------|-----|------|------|
| TED [53]      | pseudo label | 9     | -     | -        | En      | ✓    | >100     | -    | -   | 1400 | 97h  |
| S2G [21,22]   | pseudo label | 14    | 42    | 2D LM    | En      | -    | 6        | -    | -   | N/A  | 33h  |
| MPI [48]      | mo-cap       | 23    | -     | -        | -       | ✓    | 1        | 11   | -   | 1408 | 1.5h |
| VOCA [16]     | mo-cap       | -     | -     | 3D Mesh  | En      | -    | 12       | -    | -   | 480  | 0.5h |
| Takechi [47]  | mo-cap       | 24    | 38    | -        | Jp      | -    | 2        | -    | -   | 1049 | 5h   |
| Trinity [18]  | mo-cap       | 24    | 38    | -        | En      | ✓    | 1        | -    | -   | 23   | 4h   |
| BEAT (Ours)   | mo-cap       | 27    | 48    | 3D BSW   | E/C/S/J | ✓    | 30       | 8    | ✓   | 2508 | 76h  |

Additionally, we propose a baseline neural network architecture, Cascaded Motion Network (CaMN), which learns synthesizing body and hand gestures by inputting all six modalities mentioned above. The proposed model consists of cascaded encoders and decoders for enhancing the contribution of audio and facial modalities. Besides, in order to evaluate the semantic relevancy, we propose Semantic-Relevant Gesture Recall (SRGR), which weights Probability of Correct Keypoint (PCK) based on semantic scores of the ground truth data.

Overall, our contributions can be summarized as follows:

- We release BEAT, which is the first gesture dataset with semantic and emotional annotation, and the largest motion capture dataset in terms of duration and available modalities to the best of our knowledge.
- We propose CaMN as a baseline model that inputs audio, text, facial blendweight, speaker identity, emotion and semantic score to synthesize conversational body and hand gestures through cascaded network architecture.
- We introduce SRGR to evaluate the semantic relevancy as well as the human preference for conversational gestures.

Finally, qualitative and quantitative experiments demonstrate the data quality of BEAT, the state-of-the-art performance of CaMN and the validness of SRGR.

---

## 2. Related Work

**Conversational Gestures Dataset.** We first review mo-cap and pseudo-label conversational gestures datasets. Volkova et al. [48] built a mo-cap emotional gestures dataset in 89 mins with text annotation, Takeuchi et al. [46] captured an interview-like audio-gesture dataset in total 3.5-hour with two Japanese speakers. Ferstl and Mcdonnell [18] collected a 4-hour dataset, Trinity, with a single male speaker discussing hobbies, etc., which is the most common used mo-cap dataset for conversational gestures synthesis. On the other hand, Ginosar et al. [21] used OpenPose [12] to extract 2D poses from YouTube videos as training data for 144 hours, called S2G Dataset. Habibie et al. [22] extended it to a full 3D body with facial landmarks, and the last available data is 33 hours. Similarly, Yoon et al. [53] used VideoPose3D [40] to build on the TED dataset, which is 97 hours with 9 joints on upper body. The limited data amount of mo-cap and noise in ground truth makes a trade-off for the trained network's generalization capability and quality. Similar to our work, several datasets are built for talking-face generation and the datasets can be divided into 3D scan face, e.g., VOCA [47] and MeshTalk [43] or RGB images [4,11,15,27,50]. However, these datasets cannot be adopted to synthesize human gestures.

**Semantic or Emotion-Aware Motion Synthesis.** Semantic analysis of motion has been studied in the action recognition and the sign-language analysis/synthesis research domains. For example, in some of action recognition datasets [26,29,13,14,44,9,35,45,41,49] clips of action with the corresponding label of a single action, e.g., running, walking [42] is used. Another example is audio-driven sign-language synthesis [28], where hand gestures have specific semantics. However, these datasets do not apply to conversational gestures synthesis since gestures used in natural conversations are more complex than single actions, and their semantic meaning differs from sign-language semantics. Recently, Bhattacharya [7] extracted emotional cues from text and used them for gesture synthesis. However, the proposed method has limitations in the accuracy of the emotion classification algorithm and the diversity of emotion categories in the dataset.

**Conditional Conversational Gestures Synthesis.** Early baseline models were released with datasets such as text-conditioned gesture [54], audio-conditioned gesture [21,46,18], and audio-text-conditioned gesture [53]. These baseline models were based on CNN and LSTM for end-to-end modelling. Several efforts try to improve the performance of the baseline model by input/output representation selection [31,20], adversarial training [19] and various types of generative modeling techniques [51,37,52,1], which can be summarized by "Estimating a better distribution of gestures based on the given conditions.". As an example, StyleGestures [2] uses Flow-based model [24] and additional control signal to sample gesture from the distribution. Probabilistic gesture generation enables generating diversity based on noise, which is achieved by CGAN [52], WGAN [51]. However, due to the lack of paired multi-modal data, the analysis of other modalities, e.g., facial expression, for gesture synthesis is still missing.

---

## 3. BEAT: Body-Expression-Audio-Text Dataset

In this section, we introduce the proposed Body-Expression-Audio-Text (BEAT) Dataset. First, we describe the dataset acquisition process and then introduce text, emotion, and semantic relevance information annotation. Finally, we use BEAT to analyze the correlation between conversational gestures and emotions and show the distribution of semantic relevance.

### 3.1 Data Acquisition

**Fig. 2. Capture System and Subject Distribution of BEAT.** (a) A 16-camera motion capture system is adopted to record data in Conversation and Self-Talk sessions. (b) Gestures are divided into four categories in Conversation session — Talking 78%, Silence 4%, Reaction 10%, Asking 8%. (c) Seven additional emotion categories are set in equal proportions in the self-talk session — Neutral 51%, Anger 7%, Happiness 7%, Fear 7%, Disgust 7%, Sadness 7%, Contempt 7%, Surprise 7%. Besides, (d) our dataset includes four languages which mainly consist of English — EN (native) 46%, EN (fluent) 35%, CN 13%, ES 3%, JP 3%, (e) by 30 speakers from ten countries with different recording duration — Actor-1 6%, Actor-2 6%, Actor-3 6%, Actor-4 6%, … Actor-30 2% (each remaining actor 2%).

**Motion Capture System.** The motion capture system shown in Figure 2a, is based on 16 synchronized cameras recording motion at 120 Hz. We use Vicon's suits with 77 markers (cf. supplementary materials for the location of markers on the body). The facial capture system uses ARKit with a depth camera on iPhone 12 Pro, which extracts 52 blendshape weights at 60 Hz. The blendshape targets are designed based on Facial Action Coding System (FACS) and are widely used by industry novice users. The audio is recorded in a 48KHz stereo.

**Design Criteria.** BEAT is equally divided into conversation and self-talk sessions, which consist of 10-min and 1-min sequences, respectively. The conversation is between the speaker and the instructor remotely, i.e., to ensure only the speaker's voice is recorded. As shown in Figure 2b, The speaker's gestures are divided into four categories talking, instantaneous reactions to questions, the state of thinking (silence) and asking. We timed each category's duration during the recording process. Topics were selected from 20 predefined topics, which cover 33% and 67% debate and description topics, respectively. Conversation sessions would record the neutral conversations without acting to ensure the diversity of the dataset. The self-talk sessions consist of 120 1-minute self-talk recordings, where speakers answer questions about daily conversation topics, e.g., personal experiences or hobbies. The answers were written and proofread by three English native speakers, and the phonetic coverage was controlled to be similar to the frequently used 3000 words [25]. We covered 8 emotions, neutral, anger, happiness, fear, disgust, sadness, contempt and surprise, in the dataset referring to [36] and the ratio of each emotion is shown in Figure 2c. Among the 120 questions, 64 were for neutral emotions, and the remaining seven had eight questions each. Different speakers were asked to talk about the same content with their personalized gestures. Details about predefined answers and pronunciation distribution are available in the supplementary materials.

**Speaker Selection and Language Ratio.** We strictly control the proportion of languages as well as accents to ensure the generalization capability of the dataset. As shown in Figure 2d, the dataset consists mainly of English data: 60h (81%), 12h of Chinese, 2h of Spanish and Japanese. The Spanish and Japanese are also 50% of the size of the previous mo-cap dataset [18]. The English component includes 34h of 10 native English speakers, including the US, UK, and Australia, and 26h of 20 fluent English speakers from other countries. As shown in Figure 2e, 30 speakers (including 15 females) from different ethnicities can be grouped into two depending on their total recording duration as 4-hour (10 speakers) and 1-hour (20 speakers), where the 1-hour data is proposed for few-shot learning experiments. It is recommended to check the supplementary material for details of the speakers.

**Recording.** Speakers were asked to read answers in self-talk sections proficiently. However, they were not guided to perform a specific style of gesture but were encouraged to show a natural, personal, daily style of conversational gestures. Speakers would watch 2-10 minutes of emotionally stimulating videos corresponding to different emotions before talking with the particular emotion. A professional speaker would instruct them to elicit the corresponding emotion correctly. We re-record any unqualified data to ensure the data's correctness and quality.

### 3.2 Data Annotation

**Text Alignment.** We use an in-house-built Automatic Speech Recognizer (ASR) to obtain the initial text for the conversation session and proofread it by annotators. Then, we adopt Montreal Forced Aligner (MFA) aligner [38] for temporal alignment of the text with audio.

**Emotion and Semantic Relevance.** The 8-class emotion label of self-talk is confirmed, and the on-site supervision guarantees the correctness. For the conversation session, annotators would watch the video with corresponding audio and gestures to perform frame-level annotation. For the semantic relevance, we get the score on a scale of 0-10 from assigned 600 annotators from Amazon Mechanical Turk (AMT). The annotators were asked to annotate a small amount of test data as a qualification check, of which only 118 annotators succeeded in the qualification phase for the final data annotation. We paid ∼ $10 for each annotator per hour in this task.

**Fig. 3. Emotional Gesture Clustering and Examples.** (a) T-SNE visualization for gestures in eight emotion categories. Gestures with different emotions are basically distinguished into different groups, e.g., the Happiness (blue) and Anger (orange). (b) Examples of Happiness (top) and Anger gestures from speaker-2.

### 3.3 Data Analysis

The collection and annotation of BEAT have made it possible to analyze correlations between conversational gestures and other modalities. While the connection between gestures and audio, text and speaker identity has been widely studied. We further discuss the correlations between gestures, facial expressions, emotions, and semantics.

**Facial Expression and Emotion.** Facial expressions and emotions were strongly correlated (excluding some of the lip movements), and we first analyze the correlation between conversational gestures and emotional categories here. As shown in Figure 3a, We visualized the gestures in T-SNE based on a 2s-rotation representation, and the results showed that gestures have different characteristics in different emotions. For example, as shown in Figure 3b, speaker-2 has different gesture styles when angry and happy, e.g., the gestures are larger and faster when angry. The T-SNE results also significantly differ between happy (blue) and angry (yellow). However, the gestures for the different emotions are still not perfectly separable by the rotation representation. Furthermore, the gestures of the different emotions appear to be confounded in each region, which is also consistent with subjective perceptions.

**Distribution of Semantic Relevance.** There is large randomness for the semantic relevance between gestures and texts, which is shown in Figure 4, where the frequency, position and content of the semantic-related gestures vary from speaker to speaker when the same text content is uttered. In order to better understand the distribution of the semantic relevance of the gestures, we conducted a semantic relevance study based on four hours of two speakers' data. As shown in Figure 4b, for the overall data, 83% of the gestures have low semantic scores (≤ 0.2). For the words-level, the semantic distribution varied between words, e.g., i and was which are sharing a similar semantic score but different in the score distribution. Besides, Figure 4c shows the average semantic scores of nine high-frequency words in the text corpus. It is to be mentioned that the scores of the Be-verbs showed are comparatively lower than that Pronouns and Prepositions which are shown in blue and yellow, respectively. Ultimately, it presents a different probability distribution to the semantically related gestures.

**Fig. 4. Distribution of semantic labels.** (a) Different speaker ID speaks in a same phase happens different levels of semantic relevance and different styles of gesture — "but money, not so much". (b) The overall semantic distribution of BEAT. (c) The semantic relevance of the high frequency words which are grouped by their lexical in different color. (d, e) Different distribution of semantic relevance happens in words i and was even sharing almost the same level of semantic relevance.

---

## 4. Multi-Modal Conditioned Gestures Synthesis Baseline

In this section, we propose a baseline that inputs all the modalities for generating vivid, human-like conversational gestures. The proposed baseline, Cascaded Motion Network (CaMN), is shown in Figure 5, which encodes text, emotion condition, speaker identity, audio and facial blendshape weights to synthesize body and hands gestures in a multi-stage, cascade structure. In addition, semantic relevancy is adopted as a loss weight to make the network generate more semantic-relevant gestures. The text, audio and speaker ID encoders network selection are referred to [53] and customized for better performance. All input data have the same time resolution as the output gestures so that the synthesized gestures can be processed frame by frame through a sequential model. The gesture and facial blendshape weights are downsampled to 15 FPS, and the word sentence is inserted with padding tokens to correspond to the silence time in the audio.

**Fig. 5. Cascaded Motion Network (CaMN).** As a multi-modal gesture synthesis baseline, CaMN inputs text, emotion label, speaker ID, audio and facial blendweight in a cascaded architecture, the audio and facial feature will be extracted by concatenating the features of previous modalities. The fused feature will be reconstructed to body and hands gestures by two cascaded LSTM+MLP decoders.
> Encoders: 𝐸T, 𝐸E, 𝐸ID, 𝐸A, 𝐸F.  Decoders: 𝐷B, 𝐷H, 𝑀𝐿𝑃B, 𝑀𝐿𝑃H.  Latents: 𝐳T, 𝐳E, 𝐳ID, 𝐳A, 𝐳F, 𝐳B, 𝐳H.  Inputs: 𝐯B, 𝐯H, Emotion Label, Speaker ID, Seed (𝑡ᵢ₋ₖ, 𝑡ᵢ, 𝑡ᵢ₊ₖ).  Outputs: 𝐯̂B, 𝐯̂H, Dis. (Real or Fake).  Example text: "far away From my Home…".

**Text Encoder.** First, words are converted to word embedding set v^T ∈ R^300 by pre-trained model in FastText [10] to reduce dimensions. Then, the word sets are fine-tuned by customized encoder E_T, which is a 8-layer temporal convolution network (TCN) [6] with skip connections [23], as

$$z^\text{T}_{i} = E_\text{T}(v^\text{T}_{i-f}, ..., v^\text{T}_{i+f}), \tag{1}$$

For each frame i, the TCN fusions the information from 2f = 34 frames to generate final latent feature of text, the set of features is note as z^T ∈ R^128.

**Speaker ID and Emotion Encoders.** The initial representation of speaker ID and emotion are both one-hot vectors, as v^ID ∈ R^30 and v^E ∈ R^8. Follow the suggestion in [53], we use embedding-layer as speaker ID encoder, E_ID. As the speaker ID does not change instantly, we only use the current frame speaker ID to calculate its latent features. On the other hand, we use a combination of embedding-layer and 4-layer TCN as the emotion encoder, E_E, to extract the temporal emotion variations.

$$z^\text{ID}_{i} = E_\text{ID}(v^\text{ID}_{i}), \quad z^\text{E}_{i} = E_\text{E}(v^\text{E}_{i-f}, ..., v^\text{E}_{i+f}), \tag{2}$$

where z^ID ∈ R^8 and z^E ∈ R^8 is the latent feature for speaker ID and emotion, respectively.

**Audio Encoder.** We adopt the raw wave representation of audio and downsample it to 16KHZ, considering audio as 15FPS, for each frame, we have v^A ∈ R^1067. We feed the audio joint with the text, speakerID and emotion features into audio encoder E_A to learn better audio features. As

$$z^\text{A}_{i} = E_\text{A}(v^\text{A}_{i-f}, ..., v^\text{E}_{i+f}; v^\text{T}_{i}; v^\text{E}_{i}; v^\text{ID}_{i}), \tag{3}$$

The E_A consists of 12-layer TCN with skip connection and 2-layer MLP, features in other modifies are concatenated with the 12th layer audio features thus the final MLP layers are for audio feature refinement, and the final latent audio feature is z^A ∈ R^128.

**Facial Expression Encoder.** We take the v^F ∈ R^52 as initial representation of facial expression. 8-layer TCN and 2-layer MLP based encoder E_F is adopt to extract facial latent feature z^F ∈ R^32, as

$$z^\text{F}_{i} = E_\text{F}(v^\text{F}_{i-f}, ..., v^\text{F}_{i+f}; v^\text{T}_{i}; v^\text{E}_{i}; v^\text{ID}_{i}; v^\text{A}_{i}), \tag{4}$$

the features are concatenated at 8th layer and the MLP is for refinement.

**Body and Hands Decoders.** We implement the body and hands decoders in a separated, cascaded structure, which is based on [39] conclusion that the body gestures can be used to estimate hand gestures. These two decoders, D_B and D_F are based on the LSTM structure for latent feature extraction and 2-layer MLP for gesture reconstruction. They would combine the features of five modalities with previous gestures, i.e., seed pose, to synthesis latent gesture features z^B ∈ R^256 and z^H ∈ R^256. The final estimated body v̂^B ∈ R^(27×3) and hands v̂^H ∈ R^(48×3) are calculated as,

$$z^\text{M}_{i} = z^\text{T}_{i} \otimes z^\text{ID}_{i} \otimes z^\text{E}_{i} \otimes z^\text{A}_{i} \otimes z^\text{F}_{i} \otimes v^\text{B}_{i} \otimes v^\text{H}_{i}, \tag{5}$$

$$\textbf{z}^\text{B} = D_\text{B}(z^\text{M}_{0}, ..., z^\text{M}_{n}), \quad \textbf{z}^\text{H} = D_\text{H}(z^\text{M}_{0}, ..., z^\text{M}_{n}; \textbf{z}^\text{B}), \tag{6}$$

$$\hat{\textbf{v}}^\text{B} = MLP_{\text{B}}(\textbf{z}^\text{B}), \quad \hat{\textbf{v}}^\text{H} = MLP_{\text{H}}(\textbf{z}^\text{H}), \tag{7}$$

z^M ∈ R^549 is the merged features for all modalities. For Equation 5, the length for the seed pose is four frames.

**Loss Functions.** The final supervision of our network is based on gesture reconstruction and the adversarial loss

$$\ell_{\text{Gesture Rec.}} = \mathbb{E}\left[\left\|\textbf{v}^{B}-\hat{\textbf{v}}^{B}\right\|_{1}\right] + \alpha \mathbb{E}\left[\left\|\textbf{v}^{H}-\hat{\textbf{v}}^{H}\right\|_{1}\right], \tag{8}$$

$$\ell_\text{Adv.} = -\mathbb{E}[\log(Dis(\hat{\textbf{v}}^{B};\hat{\textbf{v}}^{H}))], \tag{9}$$

where the discriminator input to the adversarial training is only the gesture itself. We also adopt a weight α to balance the body and hands penalties. After that, during training, we adjust the weights of L1 loss, and adversarial loss using the semantic-relevancy label λ The final loss function is

$$\ell = \lambda \beta_{0} \ell_{\text{Gesture Rec.}} + \beta_{1} \ell_{\text{Adv}}, \tag{10}$$

where β0 and β1 are predefined weight for L1 and adversarial loss. When semantic relevancy is high, we encourage the network to generate gestures spatially similar to ground truth as much as possible, thus strengthening the L1 penalty and decreasing the adversarial penalty.

---

## 5. Metric for Semantic Relevancy

We propose the Semantic-Relevant Gesture Recall (SRGR) to evaluate the semantic relevancy of gestures, which can also be interpreted as whether the gestures are vivid and diverse. We utilize the semantic scores as a weight for the Probability of Correct Keypoint (PCK) between the generated gestures and the ground truth gestures. Where PCK is the number of joints successfully recalled against a specified threshold δ. The SRGR metric can be calculated as follows:

$$D_{SRGR} = \lambda \sum \frac{1}{T \times J} \sum_{t=1}^{T} \sum_{j=1}^{J} \mathbf{1}\left[\left\|p_{t}^{j}-\hat{p}_{t}^{j}\right\|_{2} < \delta\right], \tag{11}$$

where 1 is the indicator function and T, J is the set of frames and number of joints. We think the SRGR, which emphasizes recalling gestures in the clip of interest, is more in line with the subjective human perception of gesture's valid diversity than the L1 variance of synthesized gestures.

---

## 6. Experiments

In this section, we first evaluate the SRGR metric's validity, then demonstrate our dataset's data quality based on subjective experiments. Next, we demonstrate the validity of our baseline model using subjective and objective experiments, and finally, we discuss the contribution of each modality based on ablation experiments.

### 6.1 Validness of SRGR

**Fig. 6. Comparison of Metrics by Group.** SRGR shows the consistence with human perception, and lower variance comparing with L1 Diversity in evaluation. Methods: Seq2Seq, S2G, A2G, MC, GT. Scores by group of Metrics — L1 Diversity, SRGR, Diversity, Attractiveness — Normalized Scores 1.0–5.0.

A user study is conducted to evaluate the validity of SRGR. Firstly, we randomly trim the motion sequences with rendered results into clips which are around 40s. For each clip, the participants are asked to evaluate the gesture based on its diversity which is the number of non-repeated gestures. Besides, the participants then need to score its attractiveness which should be based on the motion itself instead of the content of the speech. Totally 160 participants took part in the evaluation study, and each of them evaluated 15 random clips of gestures. There are totally 200 gesture clips including the results generated by using the methods from Seq2Seq [54], S2G [21], A2G [33], MultiContext [53], and ground truth, 40 clips for each with the same speaker data. Both of the questions follow a 5-points Likert scale. As shown in Figure 6, we found a large variance in L1 diversity even though we used 100 gesture segments to calculate the average L1 distance, (usually around 40 segments [34,33]). Secondly, generated results with strong semantic relevance but a smaller motion range, such as Seq2Seq, obtained a lower L1 diversity than A2G, which has a larger motion range, yet the statistical evidence that humans feel that Seq2Seq has higher diversity than A2G. An explanation is a human evaluating diversity not only on the range of motion but also on some other implicit features, such as expressiveness and semantic relevancy of the motion.

### 6.2 Data quality

To evaluate the captured ground truth motion data quality, we compare our proposed dataset with the widely used mocap dataset Trinity [18] and in-the-wild dataset S2G-3D [21,22]. We conducted the user study by comparing clips sampled from ground truth and generated results using motion synthesis networks trained in each dataset. The Trinity dataset has a total of 23 sequences, with 10 minutes each. We randomly divide the data into 19:2:2 for train/valid/test since there is no standard for splitting.

**Table 2. User Study Comparison with Trinity for Data Quality.** Comparing with Trinity [18], BEAT get higher user preference score in terms of ground truth data quality. "-b" and "-h" indicate body and hands, respectively.

|                 | correctness-b |       |      | correctness-h |       |      | diversity |       |      | synchrony |       |      |
|-----------------|---------------|-------|------|---------------|-------|------|-----------|-------|------|-----------|-------|------|
|                 | S2G           | A2G   | GT   | S2G           | A2G   | GT   | S2G       | A2G   | GT   | S2G       | A2G   | GT   |
| Trinity [18]    | 38.8          | 37.0  | 43.8 | 15.3          | 14.6  | 11.7 | 42.1      | 36.7  | 40.2 | 40.9      | 36.3  | 46.4 |
| BEAT (Ours)     | 61.2          | 63.0  | 56.2 | 84.7          | 85.4  | 88.3 | 57.9      | 63.3  | 59.8 | 59.1      | 63.7  | 53.6 |

**Table 3. User Study Comparison with S2G-3D.** BEAT get similar user preferences in terms of naturalness. Based on the score, the model trained on BEAT dataset would be fitted into a more physically correct, diverse, and attractive distribution.

|                       | naturalness    | correctness     | diversity      | attractiveness |
|-----------------------|----------------|-----------------|----------------|----------------|
| S2G-3D [21,22]        | 33.03 ± 1.93   | 21.17 ± 2.84    | 29.17 ± 1.81   | 28.79 ± 2.53   |
| BEAT (conversation)   | 34.16 ± 2.16   | 39.94 ± 3.97    | 34.69 ± 1.76   | 29.90 ± 2.19   |
| BEAT (self-talk)      | 32.81 ± 1.79   | 38.89 ± 3.75    | 36.14 ± 1.99   | 42.31 ± 2.40   |

We used S2G [21], as well as the SoTA algorithm A2G [33], to cover both GAN and VAE models. The output layer of the S2G model was adapted for outputting 3D coordinates. In the ablation study, the final generated 3D skeleton results were rendered and composited with audio for comparison in the user study. A total of 120 participant subjects compared the clips randomly sampled from Trinity and our dataset, with 5-20s in length. The participants were asked to evaluate gestures correctness, i.e., physical correctness, diversity and gesture-audio synchrony. Furthermore, the body and hands were evaluated separately for the gesture correctness test. The results are shown in Table 2, demonstrating that our dataset received higher user preference in all aspects. Especially for the hand movements, we outperformed the Trinity dataset by a large margin. This is probably due to the noise of the past motion capture devices and the lack of markers on the hands. Table 3 shows preference ratios (%) of 60 subjects who watch 20 random rendered 3D skeletons pairs per subjective test. Based on the score, the model trained on the BEAT dataset would be fitted into a more physically correct, diverse, and attractive distribution.

### 6.3 Evaluation of the baseline model

**Training Setting.** We use the Adam optimizer [30] to train at a learning rate of 2e-4, and the 4-speaker data is trained in an NVIDIA V100 environment. For evaluation metrics, L1 has been demonstrated unsuitable for evaluating the gesture performance [33,53] thus, we adopt FGD [53] to evaluate the generated gestures' distribution distance with ground truth. It computes the distance between latent features extracted by a pretrained network, we use an LSTM-based autoencoder as the pretrained network. In addition, we adopt SRGR and BeatAlign to evaluate diversity and synchrony. BeatAlign [34] is a Chamfer Distance between audio and gesture beats to evaluate gesture-audio beat similarity.

**Table 4. Evaluation on BEAT.** Our CaMN performs best in the term of FGD, SRGR and BeatAlign, all methods are trained on our dataset (BEAT).

|                    | FGD ↓ | SRGR ↑ | BeatAlign ↑ |
|--------------------|-------|--------|-------------|
| Seq2Seq [54]       | 261.3 | 0.173  | 0.729       |
| S2G [21]           | 256.7 | 0.092  | 0.751       |
| A2G [33]           | 223.8 | 0.097  | 0.766       |
| MultiContext [53]  | 176.2 | 0.196  | 0.776       |
| CaMN (Ours)        | 123.7 | 0.239  | 0.783       |

**Table 5. Results of Ablation Study.**

|                    | FGD ↓ | BGSR ↑ | BeatAlign ↑ |
|--------------------|-------|--------|-------------|
| full cascated      | 123.7 | 0.239  | 0.783       |
| w/o cascaded       | 137.2 | 0.207  | 0.776       |
| w/o text           | 149.4 | 0.171  | 0.781       |
| w/o audio          | 155.7 | 0.225  | 0.733       |
| w/o speaker ID     | 159.1 | 0.207  | 0.774       |
| w/o face           | 163.3 | 0.217  | 0.767       |
| w/o emotion        | 151.7 | 0.231  | 0.775       |
| w/o semantic       | 151.8 | 0.194  | 0.786       |

**Quantitative Results.** The final results are shown in Table 4. In addition to S2G and A2G, we also compare our results with text-to-gesture and audio&test-to-gesture algorithm, Seq2Seq [54] and MultiContext [53]. The results show that both our end2end model and cascaded model archive SoTA performance in all metrics (cf. supplementary materials for video results).

### 6.4 Ablation Study

**Effectiveness of Cascaded Connection.** As shown in Table 5, in contrast to the end-to-end approach, the cascaded connection can achieve better performance because we introduce prior human knowledge to help the network extract features of different modalities.

**Effectiveness of Each Modality.** We gradually removed the data of one modality during the experiment (cf. Table 5). Synchrony would significantly be reduced after removing the audio, which is intuitive. However, it still maintains some synchronizations, such as the padding and time-align annotation of the text and the lip motion of the facial expression. In contrast, eliminating weighted semantic loss improves synchrony, which means that semantic gestures are usually not strongly aligned with audio perfectly. There is also a relationship between emotion and synchrony, but speaker ID only has little effect on synchrony. The removal of audio, emotion, and facial expression does not significantly affect the semantic relevant gesture recall, which depends mainly on the text and the speaker ID. Data from each modality contributed to improving the FGD, which means using different modalities of data enhances the network's mapping ability. The unities of audio and facial expressions, especially facial expressions, improve the FGD significantly. We found that removing emotion and speaker ID also impacts the FGD scores. This is because using the integrated network increases the diversity of features, which leads to a diversity of results, increasing the variance of the distribution and making it more like the original data.

**Emotional Gestures.** As shown in Table 6, we train a classifier by an additional 1DCNN + LSTM network and invite 60 subjects each to classify 12 random real test clips (with audio). The classifier is trained and tested on speaker-4's ground truth data.

**Table 6. Emotional Gesture Classification.** The classification accuracy (%) gap between the test real and generated data (1344 clips, 10s each) is 15.85.

|           | neutral | happiness | sadness | anger | surprise | contempt | fear  | disgust | avg.  |
|-----------|---------|-----------|---------|-------|----------|----------|-------|---------|-------|
| human     | 84.29   | 74.86     | 82.65   | 88.36 | 76.12    | 71.59    | 80.94 | 72.33   | 78.89 |
| real      | 51.06   | 98.68     | 85.08   | 38.78 | 99.39    | 81.08    | 99.95 | 99.62   | 83.26 |
| generated | 36.95   | 76.83     | 62.17   | 37.46 | 77.91    | 70.61    | 81.32 | 83.03   | 67.41 |

### 6.5 Limitation

**Impact of Acting.** Self-Talk sessions might reflect the impact of acting, which is inevitable and controlled. *Inevitable:* The impact is probably caused by predefined content. However, to explore the semantic-relevancy and personality, it is necessary to control the variables, i.e., different speakers should talk in the same text and emotion so that the personality can be carefully explored. *Controlled.* Speakers recorded the conversation session first and were encouraged to keep the same style as the conversation. We also filtered out about 21h of data and six speakers due to inconsistencies in their styles.

**Calculation of SRGR.** SRGR now is calculated based on semantic annotation, which has a limitation for an un-labelled dataset. To solve this problem, training a scoring network or semantic discriminator is a possible direction.

---

## 7. Conclusion

We build a large-scale, high-quality, multi-modal, semantic and emotional annotated dataset to generate more human-like, semantic and emotional relevant conversational gestures. Together with the dataset, we propose a cascade-based baseline model for gesture synthesis based on six modalities and achieve SoTA performance. Finally, we introduce SRGR for evaluating semantic relevancy. In the future, we plan to expand cross-data checks for AU and emotion recognition benchmarks. Our dataset and the related statistical experiments could benefit a number of different research fields, including controllable gesture synthesis, cross-modality analysis and emotional motion recognition in the future.

---

## 8. Acknowledgements

This work was conducted during Haiyang Liu, Zihao Zhu, and Yichen Peng's internship at Tokyo Research Center. We thank Hailing Pi for communicating with the recording actors of the BEAT dataset.

---

## References

1. Ahuja, C., Lee, D.W., Nakano, Y.I., Morency, L.P.: Style transfer for co-speech gesture animation: A multi-speaker conditional-mixture approach. In: European Conference on Computer Vision. pp. 248–265. Springer (2020) 4
2. Alexanderson, S., Henter, G.E., Kucherenko, T., Beskow, J.: Style-controllable speech-driven gesture synthesis using normalising flows. In: Computer Graphics Forum. vol. 39, pp. 487–496. Wiley Online Library (2020) 4
3. Alexanderson, S., Sz´ekely, E., Henter, G.E., Kucherenko, T., Beskow, J.: Gener- ´ ating coherent spontaneous speech and gesture from text. In: Proceedings of the 20th ACM International Conference on Intelligent Virtual Agents. pp. 1–3 (2020) 2
4. Alghamdi, N., Maddock, S., Marxer, R., Barker, J., Brown, G.J.: A corpus of audio-visual lombard speech with frontal and profile views. The Journal of the Acoustical Society of America 143(6), EL523–EL529 (2018) 4
5. Ali, G., Lee, M., Hwang, J.I.: Automatic text-to-gesture rule generation for embodied conversational agents. Computer Animation and Virtual Worlds 31(4-5), e1944 (2020) 2
6. Bai, S., Kolter, J.Z., Koltun, V.: An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv preprint arXiv:1803.01271 (2018) 8
7. Bhattacharya, U., Childs, E., Rewkowski, N., Manocha, D.: Speech2affective-gestures: Synthesizing co-speech gestures with generative adversarial affective expression learning. In: Proceedings of the 29th ACM International Conference on Multimedia. pp. 2027–2036 (2021) 2, 4
8. Bhattacharya, U., Rewkowski, N., Banerjee, A., Guhan, P., Bera, A., Manocha, D.: Text2gestures: A transformer-based network for generating emotive body gestures for virtual agents** this work has been supported in part by aro grants w911nf1910069 and w911nf1910315, and intel. code and additional materials available at: https://gamma. umd. edu/t2g. In: 2021 IEEE Virtual Reality and 3D User Interfaces (VR). pp. 1–10. IEEE (2021) 2
9. Bloom, V., Makris, D., Argyriou, V.: G3d: A gaming action dataset and real time action recognition evaluation framework. In: 2012 IEEE Computer Society Conference on Computer Vision and Pattern Recognition Workshops. pp. 7–12. IEEE (2012) 4
10. Bojanowski, P., Grave, E., Joulin, A., Mikolov, T.: Enriching word vectors with subword information. Transactions of the association for computational linguistics 5, 135–146 (2017) 8
11. Cao, H., Cooper, D.G., Keutmann, M.K., Gur, R.C., Nenkova, A., Verma, R.: Crema-d: Crowd-sourced emotional multimodal actors dataset. IEEE transactions on affective computing 5(4), 377–390 (2014) 4
12. Cao, Z., Hidalgo, G., Simon, T., Wei, S.E., Sheikh, Y.: Openpose: realtime multi-person 2d pose estimation using part affinity fields. IEEE transactions on pattern analysis and machine intelligence 43(1), 172–186 (2019) 2, 4
13. Carreira, J., Zisserman, A.: Quo vadis, action recognition? a new model and the kinetics dataset. In: proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. pp. 6299–6308 (2017) 4
14. Chen, C., Jafari, R., Kehtarnavaz, N.: Utd-mhad: A multimodal dataset for human action recognition utilizing a depth camera and a wearable inertial sensor. In: 2015 IEEE International conference on image processing (ICIP). pp. 168–172. IEEE (2015) 4
15. Cooke, M., Barker, J., Cunningham, S., Shao, X.: An audio-visual corpus for speech perception and automatic speech recognition. The Journal of the Acoustical Society of America 120(5), 2421–2424 (2006) 4
16. Cudeiro, D., Bolkart, T., Laidlaw, C., Ranjan, A., Black, M.J.: Capture, learning, and synthesis of 3d speaking styles. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 10101–10111 (2019) 3
17. Dutta, A., Zisserman, A.: The VIA annotation software for images, audio and video. In: Proceedings of the 27th ACM International Conference on Multimedia. MM '19, ACM, New York, NY, USA (2019). https://doi.org/10.1145/3343031.3350535, https://doi.org/10.1145/3343031.3350535 19
18. Ferstl, Y., McDonnell, R.: Investigating the use of recurrent motion modelling for speech gesture generation. In: Proceedings of the 18th International Conference on Intelligent Virtual Agents. pp. 93–98 (2018) 2, 3, 4, 6, 11, 12
19. Ferstl, Y., Neff, M., McDonnell, R.: Adversarial gesture generation with realistic gesture phasing. Computers & Graphics 89, 117–130 (2020) 4
20. Ferstl, Y., Neff, M., McDonnell, R.: Expressgesture: Expressive gesture generation from speech through database matching. Computer Animation and Virtual Worlds p. e2016 (2021) 4
21. Ginosar, S., Bar, A., Kohavi, G., Chan, C., Owens, A., Malik, J.: Learning individual styles of conversational gesture. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 3497–3506 (2019) 2, 3, 4, 11, 12, 13
22. Habibie, I., Xu, W., Mehta, D., Liu, L., Seidel, H.P., Pons-Moll, G., Elgharib, M., Theobalt, C.: Learning speech-driven 3d conversational gestures from video. arXiv preprint arXiv:2102.06837 (2021) 2, 3, 4, 12
23. He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 770–778 (2016) 8
24. Henter, G.E., Alexanderson, S., Beskow, J.: Moglow: Probabilistic and controllable motion synthesis using normalising flows. ACM Transactions on Graphics (TOG) 39(6), 1–14 (2020) 4
25. Hornby, A.S., et al.: Oxford advanced learner's dictionary of current English. Oxford University Press, Oxford.[OALDCE] 6, 20, 21
26. Ionescu, C., Papava, D., Olaru, V., Sminchisescu, C.: Human3. 6m: Large scale datasets and predictive methods for 3d human sensing in natural environments. IEEE transactions on pattern analysis and machine intelligence 36(7), 1325–1339 (2013) 4
27. Jackson, P., Haq, S.: Surrey audio-visual expressed emotion (savee) database. University of Surrey: Guildford, UK (2014) 4
28. Kapoor, P., Mukhopadhyay, R., Hegde, S.B., Namboodiri, V., Jawahar, C.: Towards automatic speech to sign language generation. arXiv preprint arXiv:2106.12790 (2021) 4
29. Kay, W., Carreira, J., Simonyan, K., Zhang, B., Hillier, C., Vijayanarasimhan, S., Viola, F., Green, T., Back, T., Natsev, P., et al.: The kinetics human action video dataset. arXiv preprint arXiv:1705.06950 (2017) 4
30. Kingma, D.P., Ba, J.: Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980 (2014) 12
31. Kucherenko, T., Hasegawa, D., Kaneko, N., Henter, G.E., Kjellstr¨om, H.: Moving fast and slow: Analysis of representations and post-processing in speech-driven automatic gesture generation. International Journal of Human–Computer Interaction pp. 1–17 (2021) 4
32. Kucherenko, T., Jonell, P., van Waveren, S., Henter, G.E., Alexandersson, S., Leite, I., Kjellstr¨om, H.: Gesticulator: A framework for semantically-aware speech-driven gesture generation. In: Proceedings of the 2020 International Conference on Multimodal Interaction. pp. 242–250 (2020) 2
33. Li, J., Kang, D., Pei, W., Zhe, X., Zhang, Y., He, Z., Bao, L.: Audio2gestures: Generating diverse gestures from speech audio with conditional variational autoencoders. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 11293–11302 (2021) 2, 11, 12, 13, 25
34. Li, R., Yang, S., Ross, D.A., Kanazawa, A.: Ai choreographer: Music conditioned 3d dance generation with aist++. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 13401–13412 (2021) 11, 13, 26, 27
35. Liu, A.A., Xu, N., Nie, W.Z., Su, Y.T., Wong, Y., Kankanhalli, M.: Benchmarking a multimodal and multiview and interactive dataset for human action recognition. IEEE Transactions on cybernetics 47(7), 1781–1794 (2016) 4
36. Livingstone, S.R., Russo, F.A.: The ryerson audio-visual database of emotional speech and song (ravdess): A dynamic, multimodal set of facial and vocal expressions in north american english. PloS one 13(5), e0196391 (2018) 6
37. Lu, J., Liu, T., Xu, S., Shimodaira, H.: Double-dcccae: Estimation of body gestures from speech waveform. In: ICASSP 2021-2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). pp. 900–904. IEEE (2021) 4
38. McAuliffe, M., Socolof, M., Mihuc, S., Wagner, M., Sonderegger, M.: Montreal forced aligner: Trainable text-speech alignment using kaldi. In: Interspeech. vol. 2017, pp. 498–502 (2017) 6
39. Ng, E., Ginosar, S., Darrell, T., Joo, H.: Body2hands: Learning to infer 3d hands from conversational gesture body dynamics. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 11865–11874 (2021) 9
40. Pavllo, D., Feichtenhofer, C., Grangier, D., Auli, M.: 3d human pose estimation in video with temporal convolutions and semi-supervised training. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 7753–7762 (2019) 4
41. Perera, A.G., Law, Y.W., Ogunwa, T.T., Chahl, J.: A multiviewpoint outdoor dataset for human action recognition. IEEE Transactions on Human-Machine Systems 50(5), 405–413 (2020) 4
42. Punnakkal, A.R., Chandrasekaran, A., Athanasiou, N., Quiros-Ramirez, A., Black, M.J.: Babel: Bodies, action and behavior with english labels. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 722–731 (2021) 4, 19
43. Richard, A., Zollh¨ofer, M., Wen, Y., De la Torre, F., Sheikh, Y.: Meshtalk: 3d face animation from speech using cross-modality disentanglement. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 1173–1182 (2021) 4
44. Singh, S., Velastin, S.A., Ragheb, H.: Muhavi: A multicamera human action video dataset for the evaluation of action recognition methods. In: 2010 7th IEEE International Conference on Advanced Video and Signal Based Surveillance. pp. 48–55. IEEE (2010) 4
45. Song, S., Lan, C., Xing, J., Zeng, W., Liu, J.: An end-to-end spatio-temporal attention model for human action recognition from skeleton data. In: Proceedings of the AAAI conference on artificial intelligence. vol. 31 (2017) 4
46. Takeuchi, K., Hasegawa, D., Shirakawa, S., Kaneko, N., Sakuta, H., Sumi, K.: Speech-to-gesture generation: A challenge in deep learning approach with bi-directional lstm. In: Proceedings of the 5th International Conference on Human Agent Interaction. pp. 365–369 (2017) 4
47. Takeuchi, K., Kubota, S., Suzuki, K., Hasegawa, D., Sakuta, H.: Creating a gesture-speech dataset for speech-based automatic gesture generation. In: International Conference on Human-Computer Interaction. pp. 198–202. Springer (2017) 2, 3, 4
48. Volkova, E., De La Rosa, S., B¨ulthoff, H.H., Mohler, B.: The mpi emotional body expressions database for narrative scenarios. PloS one 9(12), e113647 (2014) 3, 4
49. Wang, J., Liu, Z., Chorowski, J., Chen, Z., Wu, Y.: Robust 3d action recognition with random occupancy patterns. In: European conference on computer vision. pp. 872–885. Springer (2012) 4
50. Wang, K., Wu, Q., Song, L., Yang, Z., Wu, W., Qian, C., He, R., Qiao, Y., Loy, C.C.: Mead: A large-scale audio-visual dataset for emotional talking-face generation. In: European Conference on Computer Vision. pp. 700–717. Springer (2020) 4
51. Wu, B., Ishi, C., Ishiguro, H., et al.: Probabilistic human-like gesture synthesis from speech using gru-based wgan. In: GENEA: Generation and Evaluation of Non-verbal Behaviour for Embodied Agents Workshop 2021 (2021) 4
52. Wu, B., Liu, C., Ishi, C.T., Ishiguro, H.: Modeling the conditional distribution of co-speech upper body gesture jointly using conditional-gan and unrolled-gan. Electronics 10(3), 228 (2021) 4
53. Yoon, Y., Cha, B., Lee, J.H., Jang, M., Lee, J., Kim, J., Lee, G.: Speech gesture generation from the trimodal context of text, audio, and speaker identity. ACM Transactions on Graphics (TOG) 39(6), 1–16 (2020) 2, 3, 4, 8, 9, 11, 12, 13, 26, 27
54. Yoon, Y., Ko, W.R., Jang, M., Lee, J., Kim, J., Lee, G.: Robots learn social skills: End-to-end learning of co-speech gesture generation for humanoid robots. In: 2019 International Conference on Robotics and Automation (ICRA). pp. 4303–4309. IEEE (2019) 2, 4, 11, 13

---

## Supplementary Material

- A. Annotation Interface and Measurement of Agreement.
- B. Details of Text Content and Speaker Information.
- C. Details of Data Release Formats.
- D. Additional Discussions for SRGR, FGD and BeatAlign.
- E. More Subjective Results and Videos.
- F. Details of Baselines Training Setting.
- G. Answers in Self-Talk Session (cf. answers.doc).

### A. Annotation Interface and Measurement of Agreement.

Our annotation interface, as shown in Figure 7a, is adapted from a modified version of VGG Image Annotator (VIA) [17] by [42]. We use the same interface for annotating both emotions and semantics. However, annotations are performed by a different group of annotators for each task. For emotion annotations, two annotators annotate the start and end times of each video segment of Conversation sessions. For semantics annotations, annotators would i) agree or disagree whether the current gesture is semantically related to the text content according to their perception; ii) if agreed, they annotate the start and end times for the current gesture; iii) and then, the select keyword(s) that they think the gesture exactly corresponds to from the list of keywords separated by a comma.

Our post-processing algorithm will input the separated keywords, text alignment and gesture segment-level semantic annotation to generate frame-level annotation. As shown in Figure 7b, the final semantic relevance for each frame is calculated as the multiplication of the gesture segment semantic score and the keyword semantic score. It is to be mentioned that two levels of semantic annotation can also be adopted separately.

**Fig. 7. Annotation Interface and Post-Processing.** (a) Annotators will give the gesture segment level and keyword level annotations — "I received one box" (3, one, box) at 9s, 10s, 11s. 1. Gesture segment level annotation. 2. Keywords from annotators. 3. Auto text alignment annotation "I received one box". (b) Post-processing algorithm will generate a frame-level semantic relevance score using segment, keyword, and text alignment annotation — Word and frame level annotation.

We calculate the inter-rater agreement rate of the annotations by Measurement of inter-rater reliability for both emotional and semantic annotations. For the emotion annotations, we present scores in Table 7, the agreement is marked only two annotators give the same label. The final agreement for around 16M frames is 96%, which is high enough that we did not conduct the annotation for emotion with more than two annotators.

**Fig. 8. Statistic on Emotion Annotation.** Left: The sum of duration in emotion annotations (in seconds). Right: Distribution of annotations number in each clip.
> Duration of emotion annotations, [a, b): 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60. Number of clips: 0, 200, 400, 600. Values: 7, 4, 0.

**Table 7. Example of inter-rater reliability calculation for emotion annotation.** a1 and a2 indicates annotator 1 and 2, respectively.

| frame | a1  | a2  | agree? |
|-------|-----|-----|--------|
| 01    | 0   | 0   | 1      |
| 02    | 1   | 2   | 0      |
| 03    | 1   | 1   | 1      |
| 04    | 1   | 0   | 0      |
| avg.  |     |     | 0.5    |

### B. Details of Text Content and Speaker Information.

The distribution of vowels and consonants for the BEAT dataset is shown in Figure 9, which is basically consistent with the frequently used 3000 words [25]. For the Conversation sessions, the questions are selected from Table 8. There are ten topics for debate and introduction, respectively, which are related to daily conversation topics. For Self-Talk session, the full answer list, including 120 answers, is attached at the end of this supplementary material, which includes the translation of four languages for 30 answers proofread by native speakers. Holding the motivation for investigating the style differences among speakers, we collected data from speakers of various countries, gender, ages and ethnicity.

**Fig. 9. Distribution of Vowel and Consonant.** The distribution of our corpus is basically consistent with that of frequently used 3000 words in [25].

**Table 8. List of Conversation Topics.**

| #  | Topics |
|----|--------|
| 1  | Do you think smart-phone has destroyed communication among friends and family? |
| 2  | Now people usually work from home, for you, which one you prefer? Face-to-face communication or work from home? |
| 3  | In general, people are living longer now. Why? Discuss the causes of this phenomenon. |
| 4  | Some people believe that the Earth is being harmed (damaged) by human activity. Others feel that human activity makes the Earth a better place to live. What is your opinion?. |
| 5  | Some people are always in a hurry to go places and get things done then take a rest. Other people prefer to take their time and live life at a slower pace. Which do you prefer? |
| 6  | Some people say that advertising encourages us to buy things we really do not need. Others say that advertisements tell us about new products that may improve our lives. |
| 7  | Some jobs (such as Salesmen) can be done by human or by robots (AI). Which do you prefer? get the service from human or robots (AI)? |
| 8  | Television, news, and other media pay too much attention to the personal lives of famous people such as public figures and celebrities |
| 9  | Is it more important to be able to work with a group of people on a team or to work independently? |
| 10 | Do you agree or disagree with the following statement? Only people who earn a lot of money are successful. |
| 11 | Introduce some places, cities, countries, or even planets |
| 12 | Introduce some celebrities, artists or you friends |
| 13 | Introduce some sports or physic knowledge. |
| 14 | Introduce some pets or plants. |
| 15 | Introduce some electronic Products, cars or other vehicles |
| 16 | Introduce some video games, musics, books, TV programs, stories, or movies. |
| 17 | Introduce some foods or chemical phenomenon. |
| 18 | Introduce some historical events. |
| 19 | Introduce some psychological phenomenon. |
| 20 | Introduce some military doctrine. |

**Table 9. Speaker information** in terms of gender, originating country, native English speaker, recording duration in English and in the second language, age and ethnicity. In the gender column, M and F stand for male and female speakers, respectively. The native column shows whether the speaker is a native English speaker. Duration is represented in hours (h).

| #  | gender | country   | native | dura. | other lan. | other dura. | age | ethnicity |
|----|--------|-----------|--------|-------|------------|-------------|-----|-----------|
| 1  | M      | US        | ✓      | 4h    | -          | -           | 25  | Caucasian |
| 2  | M      | US        | ✓      | 4h    | -          | -           | 32  | Caucasian |
| 3  | M      | US        | ✓      | 4h    | -          | -           | 40  | African   |
| 4  | M      | Australia | ✓      | 4h    | -          | -           | 26  | Asian     |
| 5  | M      | UK        | ✓      | 1h    | -          | -           | 30  | Caucasian |
| 6  | F      | US        | ✓      | 4h    | -          | -           | 27  | Caucasian |
| 7  | F      | US        | ✓      | 4h    | -          | -           | 30  | Caucasian |
| 8  | F      | US        | ✓      | 4h    | -          | -           | 31  | Asian     |
| 9  | F      | UK        | ✓      | 4h    | -          | -           | 32  | Caucasian |
| 10 | F      | UK        | ✓      | 1h    | -          | -           | 35  | Caucasian |
| 11 | M      | Arab      | -      | 4h    | -          | -           | 38  | African   |
| 12 | M      | Thailand  | -      | 1h    | -          | -           | 32  | Asian     |
| 13 | M      | China     | -      | 1h    | Chinese    | 4h          | 25  | Asian     |
| 14 | M      | China     | -      | 1h    | Chinese    | 1h          | 24  | Asian     |
| 15 | M      | China     | -      | 1h    | Chinese    | 1h          | 40  | Asian     |
| 16 | M      | China     | -      | 1h    | -          | -           | 32  | Asian     |
| 17 | M      | Japan     | -      | 1h    | Japanese   | 1h          | 32  | Asian     |
| 18 | M      | Japan     | -      | 1h    | -          | -           | 22  | Asian     |
| 19 | M      | Peru      | -      | 1h    | Spanish    | 1h          | 27  | Caucasian |
| 20 | M      | Spain     | -      | 1h    | Spanish    | 1h          | 30  | Caucasian |
| 21 | F      | China     | -      | 1h    | Chinese    | 4h          | 31  | Asian     |
| 22 | F      | China     | -      | 1h    | Chinese    | 1h          | 24  | Asian     |
| 23 | F      | China     | -      | 1h    | Chinese    | 1h          | 26  | Asian     |
| 24 | F      | China     | -      | 1h    | -          | -           | 32  | Asian     |
| 25 | F      | Japan     | -      | 1h    | Japanese   | 1h          | 24  | Asian     |
| 26 | F      | Japan     | -      | 1h    | -          | -           | 26  | Asian     |
| 27 | F      | Iran      | -      | 1h    | -          | -           | 31  | African   |
| 28 | F      | Jamaica   | -      | 4h    | -          | -           | 33  | African   |
| 29 | F      | Jamaica   | -      | 1h    | -          | -           | 24  | African   |
| 30 | F      | Russia    | -      | 1h    | -          | -           | 25  | Caucasian |

We then modelled these differences with explicit controls on styles. During data collection, we made sure the actor style was consistent. We filtered out about 21 hours of data and six speakers due to inconsistencies in their styles. The actor presented significantly different gestures in Self-Talk and Conversation sessions. For example, some speakers gestured a lot during the conversation sessions but demonstrated almost no gestures in the self-talk sessions. The number of effective speakers is 30, and the corresponding recorded data duration is 76 hours. Speaker information and duration of their recordings are available in Table 9. We have 34 and 26 hours of recordings from native and fluent English speakers, respectively, and the native/fluent duration ratio is 1.307.

### C. Details of Data Release Format.

Our final released data file format is listed below:

i) Motion capture data in BVH file format for body and hand gestures.
ii) Audio recordings in stereo WAV file format.
iii) Facial expression blendshape weights in JSON file format.
iv) Facial mesh data in FBX file format for 8 speakers.
v) Text-audio alignment annotation data in TextGrid file format.
vi) Semantics and emotion annotations in text file format.

For body and hand gestures, the position of the markers are shown in Figure 9 (image from¹ and joint names are shown in Figure 11, respectively. We use the rotation information in Euler angles as the motion representation, i.e., 75×3 rotations + 1×3 root translation.

**Fig. 10. Positions of motion capture markers.**

As shown in Figure 13, facial expressions are represented with the Facial Action Coding system (FACs) based blendshapes, where each expression only activates one part of the face (e.g., mouth area, eyes, eye-brows) at a time considering the human facial anatomy.

¹ https://sketchfab.com/3d-models)

**Fig. 11. Joint names for body and hands.** The representative human skeleton has 48 hand joints (a) and 27 body joints (b).

**Fig. 12. Motion retargeting example:** motion-driving skeleton and retargeted result.

All avatars used for demonstration were built by a Blender tool called HumanGeneratorv3². We created avatars for 8 speakers. Furthermore, we also processed motion retargeting on the body bone animation. Thanks for giving the exception of license from the HumanGenerator team. These facial mesh data will be released together to better visualize the facial data recordings as an asset of the BEAT dataset.

**Fig. 13. The names for FACs (Facial Action Coding system) based blendshapes.**

² https://www.humgen3d.com/

### D. Additional Discussions for SRGR, FGD and BeatAlign.

In the main paper, we demonstrate the SRGR is closer to human perception in the terms of diversity and attractiveness in comparison to the L1 Diversity in [33], considering the score distribution for each group of gesture clips. Here, we list the sum of scores distribution from all gesture clips in Figure 14. The experimental results are shown in Figure 14 (left), which implies that there is a strong correlation between the attractiveness of a gesture and its diversity. More importantly, Figure 14 (right) shows that SRGR is closer to the human perception in evaluating the diversity and attractiveness of gesture than the equal weight sum of L1 distance.

**Fig. 14. User Study Results for SRGR.** Left: The proportional histogram shows the distribution of the score of 5-point Likert scale. Right: The scores of comparison study illustrate that SRGR is more akin to subjective human perception in term of diversity and attractiveness when evaluating a gesture.
> Subjective Evaluation — Attractiveness: 2.96%, 1.85%, 16.30%, 24.44%, 26.67%; Diversity: 29.63%, 7.78%, 22.22%, 36.30%, 31.85%.
> Comparison Study — Ours, L1 Div, Div, Att — :1 point, :2 point, :3 point, :4 point, :5 point.

In addition, we also investigate two other metrics: Frechet Gesture Distance (FGD) [53] and BeatAlign [34]. We observed that they have few limitations for gesture synthesis evaluation. The calculation of FGD mainly depends on the gesture feature representation, but there is no common or well-defined gesture feature representation standard, due to different number of joints and different duration of analyzed segments. Besides, we found that some synthesized gesture sequences in the results received relatively constant FGD scores, however, there are obvious jitters that occurred in these gesture sequences. Although this problem might be solved by evaluating jointly with BeatAlign, it still suggests a better detection of physical correctness, or exploring a more generalized gesture feature extraction network.

The correctness of BeatAlign [34] was verified on dance generation. Therefore, we propose to verify the feasibility and error rate of it on conversational gesture generation. Unlike dance generation, we extract the RMS onset of the audio as the audio beat, and for the gestures we take the local minimum of the velocity. The experimental results show that: i) for a random sample of 300 gestures clips, there is a 6% higher score than GT; ii) for 100 gestures clips with 0.1 second steps and five seconds of panning back and forth, there is an average precision of 83%; iii) Single directional evaluation has higher precision than the bi-directional evaluation (71%), and non-exponential evaluation (59%). Thus, although BeatAlign can be used as a metric to evaluate audio-gesture synchrony in conversational gesture generation, there is still room for improvement.

We also list formulas of L1 Div., FGD, and BeatAlign bellow for reference:

L1 diversity, which is the equal weight sum of L1 distance from different N clips, as

$$L1\ Div. = \frac{1}{2 N (N-1)} \sum_{t=1}^{N} \sum_{j=1}^{N} \left\|p_{t}^{i}-\hat{p}_{t}^{j}\right\|_{1}, \tag{12}$$

FGD[53] is the FID calculated by a pretrained gesture encoder, as

$$\operatorname{FGD}(\textbf{m}, \hat{\textbf{m}}) = \left\|\mu_{r}-\mu_{g}\right\|^{2} + \operatorname{Tr}\left(\Sigma_{r}+\Sigma_{g}-2\left(\Sigma_{r} \Sigma_{g}\right)^{1/2}\right), \tag{13}$$

where µr and Σr are the first and second moments of the latent features distribution zr of real human gestures m, and µg and Σg are the first and second moment of the latent features distribution zg of generated gestures m̂. BeatAlign [34] is calculated as

$$\text{BeatAlign} = \frac{1}{G} \sum_{b_{G}\in G} \exp\left(-\frac{\min_{b_{A}\in A}\left\|b_{G}-b_{A}\right\|^{2}}{2 \sigma^{2}}\right), \tag{14}$$

Where G, A is the set of gesture beat and audio beat, respectively. σ is adjusted based on fps and we set 0.3 in our paper.

### E. More Subjective Results and Videos.

The subjective results of generated gestures are shown in Figure 15. More video results and data are available on the project page. We also provide results on other languages, e.g., Japanese data.

**Fig. 15. Results Visualization.** Ground truth (top) and generated results with neutral (middle) and fear (down) emotions.
> "…and beautiful, I have a big closet and it's packed with so many …… that I like on my drama and animations. I put up pictures …"

### F. Details of baseline training

Currently, we do not split the dataset based on speaker, i.e., some speakers only exist in the validation/test data, since the speaker ID is one of the inputs. For each speaker, we use the ratio 10:1:1 for the train/valid/test data splits. For baseline training, we select the best model based on the lowest validation FGD score during training for all baseline models. The final selected epoch is listed in Table 10.

**Table 10. Best Epoch for Baselines.**

|     | Seq2Seq | S2G   | A2G   | MultiContext | Ours (CaMN) |
|-----|---------|-------|-------|--------------|-------------|
| FGD | 261.3   | 256.7 | 223.8 | 176.2        | 123.7       |
