# Impact of Personality on Generation of Co-speech Nonverbal Behaviors Represented by 3D Skeleton Pose

**Ryo Ishii**
Human Informatics Laboratories, NTT, Inc.
Yokosuka-shi, Kanagawa, Japan
ryoct.ishii@ntt.com

**Shinichiro Eitoku**
Human Informatics Laboratories, NTT, Inc.
Yokosuka-shi, Japan
shinichirou.eitoku@ntt.com

**Yoshihide Sato**
Human Informatics Laboratories, NTT, Inc.
Yokosuka-shi, Japan
yoshihide.sato@ntt.com

---

## Abstract
In this study, we examine how incorporating personality traits into a nonverbal behavior generation model for upper-body motion (head, arms, and posture) affects the quality and characteristics of the generated behaviors. We first constructed a multimodal dialogue corpus containing speech audio, transcripts, 3D upper-body skeleton data, and participants’ Big Five personality scores, and then used the corpus to develop a model that predicts 3D skeleton coordinates from speech, text, and personality traits. 

Objective evaluation showed that the model with personality input more accurately reproduced individualized behaviors aligned with personality traits. The generated gestures also reflected the relationship between gesture expressivity and personality. Subjective evaluation further showed that observers could reliably perceive intended differences in personality levels—specifically, high vs. low Big Five scores—based only on the generated movements. These findings demonstrate that modeling personality traits enables the generation of agent behaviors that are both personality-consistent and perceptible to users.

**Keywords:** speech-to-gesture, big five, personality, generation model

---

## 1 Introduction
In human communication, nonverbal behaviors such as nodding, facial expressions, hand gestures, and upper-body posture convey a wide range of emotions and intentions. Enabling virtual agents or robots to display appropriate nonverbal behaviors improves their naturalness and enhances communication. For example, body motions can increase persuasiveness and aid comprehension. Many studies have explored the automatic generation of such motions, and recent machine learning-based approaches have made notable progress in generating realistic co-speech nonverbal behaviors represented by 3D skeleton poses.

Nonverbal behaviors differ widely among individuals and are influenced by personality traits. Research shows that the Big Five traits affect such behaviors, and that humans can perceive personality differences from agents’ nonverbal cues. These findings suggest that personality-consistent body motions may yield more natural and favorable impressions.

This paper investigates whether incorporating personality traits into co-speech nonverbal behavior generation represented by 3D skeleton poses improves personalization. Our aim is to build a model that can predict personality-adaptive upper-body motions represented by 3D skeleton poses from speech, text, and Big Five traits. To support this, we created a Japanese dialogue corpus including transcripts, 3D upper-body skeleton data, and participants’ Big Five scores, and then using this corpus, we developed a generation model and evaluated both the behavioral accuracy and human perception of personality in the generated motions.

---

## 2 Related Work

### 2.1 Co-speech Nonverbal Behavior Generation
Numerous studies have investigated ways of enabling virtual agents to generate appropriate nonverbal behaviors. Early approaches utilized speech (especially spoken language) to infer predefined labels for nonverbal behavior events, such as nods, smiles, or beat gestures. While these labels could be combined to control behavior patterns, the realism and human-likeness of the resulting motions were limited.

More recent work has generated human-like co-speech skeleton poses by using speech and language features. These models directly produce 3D coordinate data, allowing for natural, lifelike co-speech nonverbal behaviors. However, to the best of our knowledge, none of these methods explicitly integrate personality traits (e.g., the Big Five) into 3D motion generation.

Other studies have examined the link between personality traits and nonverbal behavior. Ishii et al. proposed a model that generates nonverbal behavior labels (e.g., “nodding”, “iconic gesture”, “gazing at partner”) conditioned on Big Five traits and showed that the label distributions varied depending on personality input. More recently, Shibasaki et al. introduced the Personality-Aware Interaction Diffusion Model (PIDM), which generates human-like skeleton poses in dyadic interactions by conditioning them on the behaviors of the conversation partner and personality traits. 

Although PIDM focuses on interactional motion rather than speech-driven motion and manipulates only one factor (extraversion), their results suggest that Big Five information can alter the distribution of generated poses. However, no prior research has examined the effect of Big Five traits on models that generate co-speech 3D skeleton poses from speech and spoken language, nor whether people can perceive personality differences from such outputs. At the same time, although prior works address different generation tasks from ours, they still provide supportive evidence for our approach of incorporating Big Five traits to control human-like skeleton poses generated from speech and spoken language.

Our study addresses this gap by exploring how Big Five traits can support the generation of 3D skeleton-based co-speech nonverbal behaviors from speech and spoken language, and whether these personality differences are perceptible to human observers.

### 2.2 Relationships between Personality Traits and Nonverbal Behavior
Several studies have demonstrated a link between the Big Five personality traits—the most widely accepted model in psychology—and nonverbal behaviors through statistical analysis. Specifically, spatial attributes such as body attitude, gesture amplitude, behavior direction, smoothness, and fluidity have been identified as key personality indicators.

Extraversion has particularly been shown to influence nonverbal behavior. For example, leaning forward and head tilting correlate positively with extraversion. Extraverts tend to be more energetic, show higher gesture rates, and exhibit stronger or broader movements, while introverts’ gestures tend to be slower and persist longer. Riggio found that extraverts exhibit more “body emphasis”—frequent head movements, parallel hand gestures, leg activity (position, bouncing, shaking), and posture shifts. Lippa also noted that extraverts often use their whole body when gesturing and tend to tilt their heads and raise their shoulders. Extraverts are believed to maintain more eye contact, and body orientation aligned with gaze also signals extraversion. Smith and Wang et al. further found that hand and arm movements are influenced by all five personality traits.

These previous research findings support the validity of our approach to use the Big Five for automatically generating co-speech nonverbal behaviors represented by 3D skeleton poses.

### 2.3 Personality Traits and Nonverbal Behavior in Virtual Agents
Some researchers have experimentally implemented different nonverbal behaviors in virtual agents and evaluated whether humans can perceive personality from nonverbal behaviors. They demonstrated that a human can perceive the differences in personality traits (Big Five) on the basis of the differences in the nonverbal behavior of a conversational agent. These results support the belief that humans have a more natural and positive impression toward an agent when appropriate nonverbal behaviors related to the personality expressed by the agent are generated. Therefore, in the body-motion generation of virtual agents or robots, it is important to consider personality traits.

---

## 3 Corpus
Corpora of dyadic dialogues have been constructed in various languages. However, to our knowledge, no existing corpus provides time-series data of participants’ speech and language, motion capture (3D skeleton pose), and Big Five traits in Japanese dialogue. Therefore, we constructed a new dialogue corpus that includes all of these components. This new corpus is an extension of a dyadic dialogue corpus previously constructed by Ishii et al., with the addition of motion capture data.

### 3.1 Speech Audio and Spoken Language
Our corpus captures both verbal and nonverbal behaviors along with Big Five personality traits. It consists of 12 face-to-face conversations, each between a different pair of Japanese participants (male and female, aged 20s–50s) who had never met before. Each pair had one session and sat facing each other. All participants provided written informed consent. The data collection was approved by the ethics committee of our institution.

To ensure topic diversity, two types of conversations were used. The first was a descriptive task using a “Tom & Jerry” cartoon. Participants watched a short silent cartoon and then, in a 10-minute session, one participant explained the content to the other, who could ask questions freely. The second was a free discussion on general topics such as tax or social welfare, with no restrictions on content or turn-taking.

Audio was recorded using lightweight headset microphones. The conversations were video-recorded at 30 Hz. Speech segments and transcripts for each 10-minute session (120 minutes total) were extracted using a Japanese ASR system.

### 3.2 Skeleton Pose of Humans
Skeleton poses were captured using the Xsens motion capture system, yielding 3D coordinates of 23 joints. Since participants were seated and lower-body movement was minimal, only the 14 joints from the hips upward were used. Due to motion capture issues, data from four participants were excluded, resulting in a final dataset of 20 individuals.

### 3.3 Big Five Personality Traits
The Big Five scores for each individual were calculated using a standard questionnaire-based method. To ensure objectivity, ten annotators carefully reviewed all conversational videos for each participant and answered the questionnaire, assigning scores from 1 to 7 for each trait. Inter-rater agreement, measured by the intraclass correlation coefficient (ICC), averaged 0.685: 

$$ICC(2, 10) = 0.429 \text{ (Openness)}$$
$$ICC(2, 10) = 0.754 \text{ (Conscientiousness)}$$
$$ICC(2, 10) = 0.652 \text{ (Extraversion)}$$
$$ICC(2, 10) = 0.833 \text{ (Agreeableness)}$$
$$ICC(2, 10) = 0.756 \text{ (Neuroticism)}$$

These results indicate high reliability. We utilized the average scores from the ten annotators as each participant’s Big Five indicators.

---

## 4 Co-speech Nonverbal Behavior Generation with Big Five Input

### 4.1 Overview of Model Architecture
Our goal is to examine how each Big Five personality trait influences co-speech nonverbal behavior represented as 3D skeleton poses. While various models exist for gesture generation, we adopt MiX-StAGE due to its strong performance in integrating speech and text and its widely used GAN-based structure, which makes it suitable for co-speech modeling. Rather than proposing a new model, we aim to analyze how personality traits affect behavior, requiring generation that is both controllable and interpretable. 

GANs are advantageous in this context, especially for conditioning and examining relationships between latent variables and expressive motions. Though newer architectures like VQ-VAE and diffusion models improve fidelity, GANs offer the flexibility and modularity essential for analysis. Since some expressive motions linked to personality—such as abrupt or exaggerated gestures—are rare but meaningful, we incorporate AISLe to enhance training on such data via weighted sampling and resampling.

Our co-speech behavior generation model takes audio, text, and Big Five traits as input during training. It is based on a GAN framework with a Generator and a Discriminator.

### 4.2 Explanation of Training Process
The Generator takes text and audio features of speech, along with a conditioning vector for Big Five traits, and outputs 3D skeleton poses. Linguistic features are first encoded using BERT and then fused with audio features via a Multimodal Transformer Fusion module that captures contextual and temporal dependencies. Feature processing is conducted as follows:

* **Linguistic Feature Embedding:** Each word from speech recognition is embedded into a 768-dimensional vector using a Japanese BERT model. A linear layer reduces the dimension to 256 before fusion.
* **Audio Feature Embedding:** Audio features are 64-dimensional log-mel spectrograms extracted using Librosa. These are processed by a Temporal Convolutional Network (TCN) with stacked layers of 2D convolution, batch normalization, and ReLU, transforming them into 256-dimensional vectors.
* **Positional Encoding:** To align audio features temporally, positional encoding is added, as:

$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
$$PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

Here, $pos$ denotes the position index in the sequence, $i$ is the dimension index, and $d_{\text{model}}$ represents the dimensionality of the input embeddings. This formulation follows the original definition of positional encoding in the Transformer model, where sinusoidal functions with different frequencies are utilized to inject sequential order information into the embeddings.

We denote the audio and text feature dimensions as $h_a$ and $h_t$, respectively, and the shared hidden dimension as $h$. Accordingly, the projection matrices are defined as:

$$W_{Qa} \in \mathbb{R}^{h_a \times h}, \quad W_{Kt}, W_{Vt} \in \mathbb{R}^{h_t \times h}$$

Given the input sequences, the projected representations are:

$$Q_a = Z_a W_{Qa} \in \mathbb{R}^{T \times h}$$
$$K_t = Z_t W_{Kt} \in \mathbb{R}^{T \times h}$$
$$V_t = Z_t W_{Vt} \in \mathbb{R}^{T \times h}$$

The cross-modal attention is then computed as:

$$Z_{at} = \text{softmax}\left(\frac{Q_a K_t^\top}{\sqrt{h}}\right) V_t$$

where $Q_a$, $K_t$, and $V_t$ denote the projected query, key, and value representations for audio and text, respectively. The cross-modal attention computes a weighted combination of text features $V_t$ according to the similarity between the audio queries $Q_a$ and the text keys $K_t$. The scaling factor $\sqrt{h}$ ensures stable gradients and follows the standard formulation of Transformer-based attention.

Then, the outputs of the TCN, Transformer Fusion (both 256D), and embedded Big Five traits (5D) are concatenated into a 517D feature and fed to a Convolutional Encoder that compresses it to 256D via two fully connected layers. This is passed to a 1D U-Net that models temporal dependencies using convolution and upsampling layers.

The encoder output branches into two parts: 
1. A Cluster Classification Block that classifies motion into one of eight clusters using a 6-layer convolutional network.
2. Eight Decoder Blocks, one for each cluster, receiving a 266D input (U-Net output + 10D noise) and outputting keypoint sequences via five 1D conv layers. 

The Generator’s output is the weighted sum of all decoders’ outputs, weighted by softmax scores from the Cluster Classifier. Finally, the generated sequence (fake pose) is converted to velocity and concatenated with the conditioning input. This is then input to the Discriminator, which consists of a convolutional encoder followed by fully connected layers, where it is used to distinguish real from fake sequences.

### 4.3 Loss Functions
The model is trained with the following three loss functions:

**Pose Loss.** Measures the $L_2$ distance between the real and generated poses. Let $Y_p$ be the ground-truth pose, $X_a$ the audio features, $X_t$ the text features, and $G_\theta$ the generator with parameters $\theta$. The pose loss is defined as:

$$L_{\text{pose}} = \mathbb{E}_{Y_p, X_a, X_t} [\| Y_p - G_\theta(X_a, X_t) \|_2]$$

**Adversarial Loss (GAN Loss).** Encourages the generator to produce poses indistinguishable from real ones. Let $D_\eta$ be the discriminator with parameters $\eta$, and $\gamma$ be the weight term of the adversarial loss. We increased $\gamma$ by 0.1 every 300 training steps, up to a maximum value of 2. This schedule was applied throughout the training process. The loss is given by:

$$L_{\text{adv}} = \mathbb{E}_{Y_p} [\log D_\eta (Y_p)] + \gamma \mathbb{E}_{X_a, X_t} [\log(1 - D_\eta(G_\theta(X_a, X_t)))]$$

**Label Classification Loss.** Measures the accuracy of motion cluster prediction. Let $\Phi$ be the ground-truth label, $Z$ the classifier input, and $H$ the classifier function. The loss is:

$$L_{\text{label}} = \mathbb{E}_{\Phi, Z} [\text{CCE}(\Phi, H(Z))]$$

where $\text{CCE}$ is the categorical cross-entropy.

**Overall Loss.** The model jointly optimizes the generator and discriminator via the following minimax formulation:

$$\max_\eta \min_\theta [ -L_{\text{pose}} + L_{\text{adv}} + L_{\text{label}} ]$$

This training objective enables the model to generate co-speech behaviors that are realistic, expressive, and reflect individual personality traits.

---

## 5 Experiment on Effect of Big Five on Generation of Nonverbal Behaviors Represented by 3D Skeleton Pose

### 5.1 Objective Evaluation

#### 5.1.1 Experiment Procedure
In co-speech gesture generation, it is standard to evaluate how closely generated motion matches ground-truth data. A prior study compared models using both spoken text and personality traits versus text-only input. We adopt a similar strategy, testing whether conditioning on the personality traits of Person B allows the model to generate gestures that resemble Person B, even when the speech comes from Person A. This setup assesses whether manipulating personality input changes the generated behavior for a fixed speech input. 

As a baseline, we compare against a model that generates behavior from Person A’s speech alone. If the Big Five-conditioned model produces gestures closer to Person B’s ground truth than the baseline, we can conclude that personality input improves trait-reflective generation.

We compare two models: the Big Five-conditioned model (Section 4) and a baseline without personality input. Using 10-fold cross-validation on 20 individuals (Section 3), each fold trains on 18 and tests on 2. For each test pair (A and B), we generate gestures using A’s speech and B’s traits, then measure the similarity with B’s ground-truth gestures. Roles are then swapped so both serve as A and B. This protocol evaluates how personality input affects generation for unseen individuals. The 10-fold setup ensures comprehensive coverage of speech–trait combinations across the dataset.

#### 5.1.2 Evaluation Metrics
To evaluate 3D gesture generation quality, we adopt two widely utilized metrics:

* **Fréchet Gesture Distance (FGD):** Measures distributional similarity between generated and real gestures, using features extracted by a pretrained motion encoder. It captures spatial and temporal characteristics. A lower FGD indicates greater similarity and better quality.
* **Diversity:** Measures variability of gestures generated for the same speech input. Defined as average pairwise distance among multiple samples. While diversity helps prevent mode collapse, excessive variation may reduce consistency. Ideally, the diversity should match that of real gestures.

Together, FGD and Diversity enable a comprehensive evaluation of generative quality from both realism and expressiveness perspectives.

#### 5.1.3 Results
Table 1 presents the average results from 10-fold cross-validation.

| Model | FGD ($\downarrow$) | Diversity |
| :--- | :---: | :---: |
| Generation model w/o Big Five input | 1080.16 | 3.40 |
| Generation model w/ Big Five input | **502.68** | **2.27** |
| Ground truth | – | 1.81 |

**Table 1: Performance comparison based on objective metrics.**

The model with Big Five input achieved a much lower FGD score (502.68) compared to the one without (1080.16), indicating closer resemblance to real human gestures in terms of motion distribution. In terms of Diversity, the Big Five-conditioned model scored 2.27, which is notably closer to the ground truth (1.81) than the baseline model (3.40). This implies a better balance between variability and consistency. Overall, these results suggest that incorporating personality traits leads to gestures that are both more realistic and behaviorally plausible. 

Furthermore, conditioning on Person B’s personality while using Person A’s speech enables the generation of gestures that reflect Person B’s behavioral tendencies. This highlights the model’s ability to disentangle speech and personality inputs and utilize personality traits to modulate expressive behavior in a meaningful way.

### 5.2 Evaluation with Gesture Expressivity Parameters

#### 5.2.1 Experimental Procedure
To assess whether a model conditioned on Big Five traits can reproduce the relationship between personality and nonverbal behavior found in ground-truth data, we conducted an analysis focusing on the expressivity of hand gestures—an upper-body behavior known to vary by personality. For evaluation, we use the six expressivity parameters proposed by Pelachaud, as summarized in Table 2.

| Parameter | Definition |
| :--- | :--- |
| Spatial extent | Measure of movement (e.g., how much space is used) |
| Temporal extent | Measure of movement over time (e.g., speed, duration) |
| Power | Dynamic characteristics of movement (e.g., weak/relaxed vs. strong/tense) |
| Fluidity | Smoothness and continuity of movement (e.g., smooth/graceful vs. abrupt/jerky) |
| Repetition | Repetition of a specific movement rhythm |
| Overall activity | Indicator of the amount of movement (e.g., frequency) |

**Table 2: 6-dimensional gesture expressivity parameters.**

These dimensions were originally proposed to describe emotional expression through gestures, and later applied to intercultural gesture analysis. Prior work has suggested that they can be used to quantitatively analyze expressive differences in nonverbal behavior and link them to personality traits. However, since these six parameters were defined conceptually rather than quantitatively, numerical representations must be established to utilize them as metrics.

In this study, we focus on four parameters—“Spatial extent”, “Temporal extent”, “Power”, and “Fluidity”—that can be computed without explicit segmentation of gesture intervals. The remaining two, “Repetition” and “Overall activity”, require gesture interval detection, which is not compatible with our model that directly generates 3D skeleton poses. Therefore, we limit our analysis to the four computable parameters.

We define the method for computing the four expressivity parameters as follows.

**Spatial Extent.** Spatial extent measures the physical size of a gesture. The horizontal extent $\text{Spatial}_{[x]}$ is defined as the maximum normalized distance between the left and right wrists along the x-axis, calculated per frame within a gesture interval. The vertical extent $\text{Spatial}_{[y]}$ is the maximum distance between the right wrist and right shoulder along the y-axis, normalized using a participant-specific scale factor. These are computed as:

$$\text{Spatial}_{[x]} = \max_{t=0,1,\dots,n} \left( \frac{LW_t[x] - RW_t[x]}{LS_t[x] - RS_t[x]} \right)$$
$$\text{Spatial}_{[y]} = \max_{t=0,1,\dots,n} \left( \frac{RS_t[y] - RW_t[y]}{C_{\text{scale}}} \right)$$

where $LW_t[x]$ and $RW_t[x]$ are the x-coordinates of the left and right wrists at time $t$, while $RS_t[x]$ and $LS_t[x]$ denote the right and left shoulders. $\text{Spatial}_{[y]}$ uses $RW_t[y]$ and $RS_t[y]$, the y-coordinates of the right wrist and shoulder, normalized by $C_{\text{scale}} = 1 + (Neck_i[y] - Nose_i[y])/3$, where $Neck_i[y]$ and $Nose_i[y]}$ are the y-coordinates of the neck and nose at time $i$. In our corpus, a 0.1 difference in $\text{Spatial}_{[x]}$ corresponds roughly to one palm’s width.

**Temporal Extent.** Temporal extent measures the gesture’s speed. $\text{Temporal}_{[x]}$ and $\text{Temporal}_{[y]}$ represent the average per-second change in the x- and y-coordinates of the right wrist, respectively, normalized by body size. These are computed as follows:

$$\text{Temporal}_t[axis] = \frac{|RW_t[axis] - RW_{t-1}[axis]|}{C_{\text{scale}}}, \quad axis = \{x, y\}$$
$$\text{Temporal}_{[x]} = \frac{\sum_{t=1}^{n-1} \text{Temporal}_t[x] \cdot C_{\text{time}}}{n - 1}$$
$$\text{Temporal}_{[y]} = \frac{\sum_{t=1}^{n-1} \text{Temporal}_t[y] \cdot C_{\text{time}}}{n - 1}$$

Here, $axis$ denotes the x or y direction, and $C_{\text{time}}$ is the video frame rate (29.97 fps).

**Power.** Power represents the acceleration of the gesture. Using the velocity values defined in the Temporal Extent, the x- and y-direction accelerations $\text{Power}_{[x]}$ and $\text{Power}_{[y]}$ are computed as follows:

$$\text{Power}_t[axis] = |\text{Temporal}_t[axis] - \text{Temporal}_{t-1}[axis]|, \quad axis = \{x, y\}$$
$$\text{Power}_{[x]} = \frac{\sum_{t=2}^{n-2} \text{Power}_t[x] \cdot C_{\text{time}}}{n - 2}$$
$$\text{Power}_{[y]} = \frac{\sum_{t=2}^{n-2} \text{Power}_t[y] \cdot C_{\text{time}}}{n - 2}$$

**Fluidity.** Fluidity captures the smoothness of wrist movement, defined as the change in acceleration. Using the Power values, the x- and y-direction measures $\text{Fluidity}_{[x]}$ and $\text{Fluidity}_{[y]}$ are calculated as follows:

$$\text{Fluidity}_t[axis] = |\text{Power}_t[axis] - \text{Power}_{t-1}[axis]|, \quad axis = \{x, y\}$$
$$\text{Fluidity}_{[x]} = \frac{\sum_{t=3}^{n-3} \text{Fluidity}_t[x] \cdot C_{\text{time}}}{n - 3}$$
$$\text{Fluidity}_{[y]} = \frac{\sum_{t=3}^{n-3} \text{Fluidity}_t[y] \cdot C_{\text{time}}}{n - 3}$$

We trained the co-speech nonverbal behavior generation model with Big Five input using 90% of the data from 20 participants, reserving 10% for testing. For each test utterance, we generated nonverbal behaviors by systematically varying personality trait inputs.

Specifically, for each of the five Big Five indicators, the observed score range was divided into ten equal intervals. One indicator was varied over these intervals while the others were fixed at their dataset mean. This resulted in 50 unique trait combinations (10 values $\times$ 5 traits), producing 50 outputs per utterance. This procedure enabled controlled analysis of how personality traits affect gesture expressivity when speech and language input are held constant.

#### 5.2.2 Results
We computed Pearson correlation coefficients between the gesture expressivity parameters and the five Big Five traits utilizing the outputs of the generation model with Big Five input. The same analysis was performed on ground-truth data. The model showed several statistically significant correlations, many of which were consistent with those in the ground-truth data, suggesting that it effectively captures the relationship between personality traits and gesture expressivity.

To further assess this, we classified correlations into three categories—positive, none, and negative—and calculated the match rate between the model and ground-truth for each Big Five trait across eight expressivity parameters (four dimensions $\times$ two axes, x/y). The results were: 
* Agreeableness: 100% (8/8)
* Conscientiousness: 50% (4/8)
* Extraversion: 100% (8/8)
* Neuroticism: 75% (6/8)
* Openness: 50% (4/8)

All traits exceeded the chance level of 33.3%. These results demonstrate that the model with Big Five input can reproduce the personality–gesture correlation structure observed in real behavior.

### 5.3 Subjective Evaluation

#### 5.3.1 Experiment Procedure
Objective evaluation using pose data focuses on geometric and kinematic aspects, which do not always correspond directly to the subjective impression of the motion. Therefore, in the field of co-speech nonverbal behavior generation, subjective evaluation—based on human impressions of animations rendered on humanoid CG characters—is considered particularly important.

In this study, we evaluated whether the personality traits intended by our co-speech nonverbal behavior generation model with Big Five input could be perceived by observers. To do so, we generated 3D skeleton poses using the model under varying Big Five scores and applied them to humanoid CG animations. Participants then observed these animations and rated the perceived personality traits.

We designed ten experimental conditions by manipulating each of the five Big Five indicators using the minimum and maximum values observed in our corpus of 20 individuals. For each condition, only one personality trait was set to its extreme (maximum or minimum), while the remaining four were set to the average value. The conditions were as follows:

* **Openness-High:** Openness = 5.45, others = average
* **Openness-Low:** Openness = 3.14, others = average
* **Conscientiousness-High:** Conscientiousness = 5.13, others = average
* **Conscientiousness-Low:** Conscientiousness = 3.09, others = average
* **Extraversion-High:** Extraversion = 5.78, others = average
* **Extraversion-Low:** Extraversion = 2.45, others = average
* **Agreeableness-High:** Agreeableness = 5.51, others = average
* **Agreeableness-Low:** Agreeableness = 3.42, others = average
* **Neuroticism-High:** Neuroticism = 4.23, others = average
* **Neuroticism-Low:** Neuroticism = 2.63, others = average

The average values for the Big Five traits used were: Openness = 4.29, Conscientiousness = 4.07, Extraversion = 4.35, Agreeableness = 4.60, and Neuroticism = 3.38.

For each of the ten conditions, we generated nonverbal behaviors and applied them to CG animations. After viewing each animation, participants rated the perceived Big Five traits using a questionnaire. If the perceived traits aligned with the manipulated input conditions, it would indicate that our model effectively reflects the input Big Five parameters in the generated behaviors.

To conduct this experiment, we divided the data from 20 individuals into 90% for training and 10% for testing. After training the model, we randomly extracted a 30-second speech segment for each of the 20 participants, resulting in 20 speech scenes. Using the corresponding speech, text, and personality trait input, the model generated nonverbal behaviors under each of the ten conditions, yielding 20 animations per condition.

The CG rendering was performed using Blender. To import the generated 3D skeleton pose into Blender, the data were first converted into the Biovision Hierarchy (BvH) format. Since the generated poses are in 3D coordinate format, they were transformed into rotational representations suitable for animation. For the CG character model, we used the Y-Bot model provided by Mixamo. The generated motion was applied to this model, and participant speech audio was synchronized with the animation to create final video stimuli.

In the end, 200 videos were generated, each containing both synthesized motion and actual participant speech. Participants viewed these 200 videos one by one in a randomized order to counterbalance order effects, and evaluated the perceived personality traits of the CG character using a Big Five questionnaire.

#### 5.3.2 Results
The average Big Five scores for each condition were rated by 24 participants. To assess whether participants perceived differences between High and Low conditions, we conducted paired t-tests with Bonferroni correction.

The results showed significant differences ($p < 0.05$) across all five traits between the High and Low conditions. These findings indicate that the model successfully generates nonverbal behaviors that reflect the intended levels of personality traits, allowing observers to reliably perceive distinctions corresponding to the input Big Five values.

---

## 6 Discussion
In the objective evaluation (Section 5.1), our model was shown to generate more reproducible and individualized nonverbal behaviors by incorporating personality trait inputs. This suggests that providing an agent’s assumed personality as input may enable more personalized and consistent behavior generation.

Section 5.2 demonstrated that the model reproduces the correlation between gesture expressivity and personality traits observed in real human data. Prior studies have noted that hand gestures are particularly indicative of personality. The fact that our model can generate such expressive gestures supports the effectiveness of using 3D skeleton poses for personality-aware behavior generation.

In the subjective evaluation (Section 5.3), participants successfully perceived the intended levels of all Big Five traits from the generated behavior. This demonstrates that our model can produce personality-reflective behavior detectable by human observers.

However, the perceived differences between High and Low conditions were smaller than the differences in input scores: 
* **Input differences:** Openness: 2.31, Conscientiousness: 2.04, Extraversion: 3.33, Agreeableness: 2.09, Neuroticism: 1.60
* **Perceived differences:** Openness: 0.58, Conscientiousness: 0.56, Extraversion: 0.87, Agreeableness: 0.61, Neuroticism: 0.52

This gap is understandable, as humans infer personality from multiple modalities including language and appearance. Nevertheless, the fact that participants perceived trait changes based solely on nonverbal behavior highlights the importance of personality conditioning. These findings show that personality-aware generation not only modulates behavior but also influences how an agent’s personality is perceived, contributing to improved user experience.

---

## 7 Conclusion
In this paper, we introduced a novel generation model that predicts 3D upper-body skeleton coordinates from speech, text, and personality traits, based on a newly constructed corpus. Objective evaluations showed that incorporating personality traits enables the model to generate individualized nonverbal behaviors consistent with input traits and to reproduce the correlation between gesture expressivity and personality. Subjective evaluation further confirmed that human observers could reliably perceive the intended personality differences—specifically, high vs. low Big Five levels—based solely on generated upper-body movements. These findings highlight the potential of personality-aware nonverbal behavior generation for producing expressive and perceptually meaningful agent behaviors.

A future challenge lies in extending the analysis beyond upper-body motions to include facial expressions and full-body movements, enabling a more comprehensive understanding of the relationship between personality traits and nonverbal behavior.