# Style-Controllable Speech-Driven Gesture Synthesis Using Normalising Flows

Simon Alexanderson, Gustav Eje Henter, Taras Kucherenko and Jonas Beskow
Division of Speech, Music and Hearing, KTH Royal Institute of Technology, Stockholm, Sweden

## Abstract
Automatic synthesis of realistic gestures promises to transform the fields of animation, avatars and communicative agents. In off-line applications, novel tools can alter the role of an animator to that of a director, who provides only high-level input for the desired animation; a learned network then translates these instructions into an appropriate sequence of body poses. In interactive scenarios, systems for generating natural animations on the fly are key to achieving believable and relatable characters. 

In this paper we address some of the core issues towards these ends. By adapting a deep learning-based motion synthesis method called MoGlow, we propose a new generative model for generating state-of-the-art realistic speech-driven gesticulation. Owing to the probabilistic nature of the approach, our model can produce a battery of different, yet plausible, gestures given the same input speech signal. Just like humans, this gives a rich natural variation of motion. We additionally demonstrate the ability to exert directorial control over the output style, such as gesture level, speed, symmetry and spacial extent. Such control can be leveraged to convey a desired character personality or mood. We achieve all this without any manual annotation of the data. 

User studies evaluating upper-body gesticulation confirm that the generated motions are natural and well match the input speech. Our method scores above all prior systems and baselines on these measures, and comes close to the ratings of the original recorded motions. We furthermore find that we can accurately control gesticulation styles without unnecessarily compromising perceived naturalness. Finally, we also demonstrate an application of the same method to full-body gesticulation, including the synthesis of stepping motion and stance.

---

## 1. Introduction
The ability to automatically synthesise gestures is a key endeavour to provide compelling and relatable characters for many applications including animation, crowd simulation, virtual agents and social robots. This has however proved to be a particularly difficult problem. A major challenge is the lack of coherence in gesture production – the same speech utterance is usually accompanied by different gestures from speaker to speaker and time to time. Previous rule-based or deterministic methods fail to model this massive variation. Data-driven regression techniques minimising a mean square error instead lead to “average” gestures that are unlikely to be seen in real life. In order to model realistic motion, we need to move from deterministic to generative models that are capable of modelling the full space of plausible motion.

In this paper, we present a probabilistic generative model for speech-driven gesture synthesis that builds upon recent work on normalising flows with autoregression, especially MoGlow [HAB19]. The model can be trained on large sets of unstructured motion data without any need for manual labelling. Instead of directly regressing motion from speech, we train our system to model the *conditional probability distribution* of the motion given speech as input. Novel gestures can be sampled repeatedly from the probability distribution, yielding different but plausible gestures every time. This is not only consistent with human behaviour, but also provides great benefits for applications in virtual agents and animation. For virtual agents, the non-deterministic nature gives a rich set of gestures making the interaction more varied. For off-line applications, animators can effortlessly generate several gesture examples and then pick the one that best suits their scenario.

For any motion synthesis it is desirable to control or modify the style of the output motion. In gesture synthesis, use cases include artistic control over gesturing style to match a desired personality or mood, or automatic control over, e.g., gesture- or gaze direction. Research has found that motion statistics like average gesture velocity, spacial extent and height are correlated with the perception of personality traits [SN17, CN19, KG10]. Such statistics are easily extracted from unstructured motion data in data-driven scenarios. 

In this paper, we show that our probabilistic model is ideally suited for this kind of style control. As a demonstration, we automatically extract control parameters for average gesture speed, height, spacial extent and lateral symmetry, and then generate output gestures conditioned on this control. Evaluations show that the synthetic gestures obey the style control without unnecessarily sacrificing naturalness. Finally, we show that our method not only is capable of generating upper body gestures, but also generalises to the full body, including stance shifts, stepping and giving full-body emphasis to prominent words. For this scenario, we additionally demonstrate control over character location and direction.

Our proposed method has the benefits of requiring no manual labelling, being non-deterministic (yielding unlimited gesture variation), and being able to output full-body gestures. The contributions of our paper include:
1. Adapting MoGlow to speech-driven gesture synthesis.
2. Adding a framework for high-level control over gesturing style.
3. Evaluating the use of these methods for probabilistic gesture synthesis.

Videos can be found in the supplement as well as with the code at [github.com/simonalexanderson/StyleGestures](https://github.com/simonalexanderson/StyleGestures).

---

## 2. Related work
Gestures are essential to human non-verbal communication. McNeill [McN92] categorises co-speech gestures into *iconics*, *metaphorics*, *beats*, *deictics* and *emblems*. Out of these categories, we focus on beat gestures, since our model only takes acoustic features as input, while appropriately triggering gestures in the other categories requires a higher degree of speech understanding. Synthesis of body motion and, in particular, gestures has recently shifted from rule-based systems—comprehensively reviewed in [WMK14]—towards data-driven approaches.

### 2.1. Data-driven human body-motion generation
Several recent works have used neural networks to generate body-motion aspects such as *locomotion* [HHS\*17, HKS17, HAB19], *lip movements* [SSKS17] and *head motion* [GLM17, SB18]. A challenge in these domains is the large variation in the output given the same control. Different approaches have been employed to overcome this issue. For locomotion synthesis, studies have leveraged constraints from foot contacts to simplify the problem [HSK16, HKS17, HHS\*17]. Unfortunately, this is not applicable to speech-driven gestures. Closer to our domain is speech-driven head-motion synthesis, where Greenwood et al. [GLM17] apply a conditional variational autoencoder (CVAE) while Sadoughi & Busso [SB18] use conditional generative adversarial networks, but these methods have not been evaluated for gesture synthesis.

### 2.2. Deterministic and probabilistic gesture generation
Like body motion in general, data-driven methods are on the rise in gesture generation. Levine et al. [LKTK10] used an intermediate state between speech and gestures and a hidden Markov model to learn the mapping. They selected motions from a fixed library, which limits the range of gestures their approach can generate. Our model, in contrast, is capable of generating unseen gestures.

Recently, Hasegawa et al. [HKS\*18] designed a speech-driven neural network capable of producing 3D motion sequences. Kucherenko et al. [KHH\*19] extended this work to incorporate representation learning for the motion, achieving smoother gestures as a result. Yoon et al. [YKJ\*19] meanwhile used neural-network sequence-to-sequence models on TED-talk data to map text transcriptions to 2D gestures. Some recent works used adversarial loss terms in their training to avoid mean-collapse, while still remaining deterministic [FNM19, GBK\*19]. In another recent work, Ahuja et al. [AMMS19] conditioned pose prediction not only on the audio of the agent, but also on the audio and pose of the interlocutor. All these methods produce the same gesticulation every time for a given input, while our method is probabilistic and can produce different gestures for the same input through random sampling.

Several researchers have applied probabilistic methods to gesture generation. For example, Bergmann & Kopp [BK09] applied a Bayesian decision network to learn a model for generating iconic gestures. Their approach is a hybrid between data-driven and rule-based methods because they have rules, but they learn them from data. Chiu & Marsella [CM11] took a regression approach: a network based on restricted Boltzmann machines (RBMs) was used to learn representations of arm gesture motion, and these representations were subsequently predicted based on prosodic speech-feature inputs by another network also based on RBMs. Later, Chiu et al. [CMM15] proposed a method to predict co-verbal gestures using a machine learning model which is a combination of a feed-forward neural networks and Conditional Random Fields (CRFs). They limited themselves to a set of 12 discrete, pre-defined gestures. Sadoughi & Busso [SB19] used a probabilistic graphical model for mapping speech to gestures, but only experimented on three hand gestures and two head motions. We believe that methods that learn and predict arbitrary movements, like the one proposed herein, represent a more flexible and scalable approach than the use of discrete and pre-defined gestures.

### 2.3. Style control
Control over animated motion can be exerted at different levels of abstraction. While animators and actors have explicit control over motion, it is often of interest to control higher-level properties that relate to how they are perceived. The relation between low-level motion and these properties has been extensively studied. Studies have uncovered a significant correlations between statistical properties of the motion (such as gesticulation height, velocity and spatial extent) and the perception of personality along the Big Five personality traits [Lip98, KG10, SN17] and emotion [NLK\*13, CN19]. In particular, Smith & Neff [SN17] modify statistical properties of existing gestures and demonstrate that these modifications create distinctly perceived personalities. Normoyle et al. [NLK\*13] used motion editing to identify links between motion statistics and the emotions and emotion intensities recognised by human observers.

Another line of research considers how to use machine learning to modify motion expression, based not on emotional categories or low-level statistics but on transferring stylistic properties from other recordings onto the target motion [HPP05, XWCH15, HHKK17, SCNW19]. This is known as *style transfer*. Style can also be controlled in some underlying parameter space. Aristidou et al. [AZS\*17] present a system to modify emotional expression (valence and arousal) of a given dance motion, while Brand & Hertzmann [BH00] jointly synthesise both style and choreography without motion as an explicit input. In our work, we similarly pursue the synthesis of novel motion with continuous and instantaneous control of expression. Our approach is agnostic to the level of abstraction of the desired control space and we refer to this broadly as *style control* although our experiments are limited to controlling mid-level statistical correlates of the motion.

### 2.4. Probabilistic generative sequence models
This sub-section reviews probabilistic models of complex sequence data, especially multimedia, to connect our method of choice—MoGlow [HAB19]—to related methodologies and applied work.

Early works on probabilistic human locomotion modelling investigated Gaussian process dynamical models [WFH08], along with their predecessors GP-LVMs [GMHP04, LWH\*12], as approaches that combined autoregressive aspects with a continuous-valued hidden state. In this work, we will model pose sequences using a similarly autoregressive approach that incorporates recurrent neural networks (RNNs) for the hidden state. Unlike approaches like [GH00], where dynamics are linear if the hidden state is fixed, we use so-called “deep autoregression” [WTY18], which has produced impressive results in diverse problems such as generating intonation [WTY18], locomotion [HAB19] and video [KBE\*20].

To escape inflexible distributional assumptions, variational autoencoders (VAEs) [RMW14, KW14] can generate samples from more complex distributions by incorporating an unobservable (latent) variable. Lately, generative adversarial networks (GANs) [GPAM\*14, Goo16]—another deep-learning method using a latent variable—have been the state-of-the-art in, e.g., natural image generation [BDS19]. Especially notable for this paper are applications of GANs to synthesising speech-driven head motion [SB18] and video of talking faces [VPP19, PAM\*18, PWP18]. While GANs have been found to be capable of producing highly convincing random samples, they are notoriously difficult to train [LKM\*18].

In this work, we will use *normalising flows* [KD18, PNR\*19] for speech-driven gesture generation. Flows have gained interest since they have the same advantage as GANs of generating output by non-linearly transforming a latent noise variable, but by using a reversible neural network to do this it becomes possible to compute and maximise the likelihood of the training data, just like in classical probabilistic models like GMMs. Recent work has shown that normalising flows successfully can generate complex data such as natural images [KD18, CBDJ19], audio waveforms [PVC19] and motion data [HAB19] with impressive quality. This paper builds on the latter work by adapting it to gesture generation.

---

## 3. Method
This section introduces normalising flows and how they can be used to model speech-driven gesticulation. We will use underline to signify sequences, bold type for vectors, and non-bold type for scalars, including vector elements. Random variables and limits of summation are written in upper case, with lower case denoting specific distribution outcomes or indexing operations.

### 3.1. Normalising flows and Glow
The idea of the motion models in this paper is to learn the multi-dimensional next-step distribution of poses $\mathbf{X}$ in a stationary autoregressive model of pose sequences $\mathbf{x} = [\mathbf{x}_1, ..., \mathbf{x}_T]$ using normalising flows [PNR\*19]. The latter are a general technique for representing a large variety of continuous-valued distributions $p(\mathbf{x})$ in a manner that allows both efficient inference (probability computation) and efficient sampling from the distribution. 

The idea is to describe a complicated distribution $\mathbf{X}$ on $\mathbb{R}^D$ as an invertible non-linear transformation $\mathbf{f} : \mathbb{R}^D \to \mathbb{R}^D$ of a simple latent input distribution $\mathbf{Z}$, here a standard normal distribution $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}; \mathbf{I})$, a setup that resembles the generator structure used in many contemporary GANs. Normalising flows then construct the transformation $\mathbf{f}$ by chaining together a number of simpler invertible sub-transformations $\mathbf{f}_n : \mathbb{R}^D \to \mathbb{R}^D$, colloquially called “flows”, such that the overall transformation and its intermediate results can be written:

$$
\mathbf{x} = \mathbf{f}(\mathbf{z}) = \mathbf{f}_1(\mathbf{f}_2(... \mathbf{f}_N(\mathbf{z})))
$$

$$
\mathbf{z}_n(\mathbf{x}) = \mathbf{f}_n^{-1}(\dots \mathbf{f}_1^{-1}(\mathbf{x}))
$$

where $\mathbf{z}_0(\mathbf{x}) = \mathbf{x}$ and $\mathbf{z}_N(\mathbf{x}) = \mathbf{z}$. The probability of any given datapoint $\mathbf{x}$ under the full distribution $\mathbf{X} = \mathbf{f}(\mathbf{Z})$ can then be evaluated using the chain rule, and depends on the prior probability $p_\mathbf{Z}(\mathbf{f}^{-1}(\mathbf{x}))$ and the log-determinants of the Jacobian matrices $\partial \mathbf{z}_n / \partial \mathbf{z}_{n-1}$ of the sub-transformations $\mathbf{f}_n^{-1}$ at $\mathbf{z}_n(\mathbf{x})$. One can use this straightforward computation to tune the transformations $\mathbf{f}_n$ to maximise the exact log-likelihood of the training data using gradient-based methods.

The central design challenge of normalising flows is to devise a parametric family of $\mathbf{f}_n$-transformations that are flexible yet invertible, differentiable and has fast-to-compute Jacobian determinants. Recently, Kingma & Dhariwal [KD18] introduced a particular choice of $\mathbf{f}_n^{-1}$ called *Glow*, and demonstrated impressive results for synthesising facial images. Each flow in Glow consists of three sub-steps, of which two are learned affine transformations while the third step, called an affine coupling, is an invertible non-linear transformation whose parameters are determined by a neural network. Each sub-step has a Jacobian log determinant that is a simple sum of $D$ terms that readily arise during the computations.

### 3.2. MoGlow for gesture generation
MoGlow [HAB19] extends Glow to the problem of modelling and generating motion, by using Glow to describe the next-step distribution in an autoregressive model. It also adds control over the output and uses recurrent neural networks for long-term memory across time. 

To make the Glow transformations conditional on other information, such as the previous poses $\mathbf{x}_{t-\tau:t-1}$ and a current control signal $\mathbf{c}_t$, MoGlow simply feeds this additional conditioning information into all neural networks in the system (i.e., the affine coupling layers), similar to [PVC19]. The resulting autoregressive sequence-to-sequence model can be written:

$$
p_{\mathbf{X}|\mathbf{C}}(\mathbf{x} | \mathbf{c}) = p_{\mathbf{X}_{1:\tau}}(\mathbf{x}_{1:\tau}) \cdot \prod_{t=\tau+1}^{T} p_{\mathbf{X}_t | \mathbf{X}_{t-\tau:t-1}, \mathbf{C}_t}(\mathbf{x}_t | \mathbf{x}_{t-\tau:t-1}, \mathbf{c}_t, \mathbf{h}_t)
$$

$$
\mathbf{h}_{t+1} = \mathbf{g}(\mathbf{x}_{t-\tau:t-1}, \mathbf{c}_t, \mathbf{h}_t)
$$

We assume stationarity, meaning that $p_{\mathbf{X}_t | \mathbf{X}_{t-\tau:t-1}, \mathbf{C}_t}$ and $\mathbf{g}$ do not depend on $t$. The last equation represents the (hidden) LSTM-state evolution. In this work, we will use a sequence of neutral (mean) poses for the initial motion $\mathbf{x}_{1:\tau}$, although many other choices are possible.

For speech-driven gesture generation, the control information $\mathbf{c}_t$ will be a sub-sequence excerpted from an acoustic feature sequence $\mathbf{a} = [\mathbf{a}_1, ..., \mathbf{a}_T]$ time-aligned with $\mathbf{x}$. [HAB19] found it necessary to apply data dropout to the poses in the autoregressive inputs $\mathbf{x}_{t-\tau:t-1}$ to the next-step distribution, as models learned without such dropout were found not to respect the other control inputs $\mathbf{c}_t$.

While the original MoGlow focussed on locomotion control with zero algorithmic latency, this is not a good match for speech-driven gesture generation. Human gestures that co-occur with speech are segmented into preparation, stroke, and a retraction phase. In order to synchronise gestures with speech (e.g., perform beat-gestures concurrently with prosodic emphasis in the acoustic features), the gestures must be prepared in advance. For this reason, we let the control inputs $\mathbf{c}_t$ at time instance $t$ contain not only the current speech features $\mathbf{a}_t$, but also a window of surrounding speech features $\mathbf{a}_{t-\tau:t+r}$, where the lookahead $r$ is set so that a sufficient amount of future information can be taken into account. Subjectively, we found one second to be sufficient, but not 0.5 s.

In addition to letting gestures depend on speech, one may wish to exert further control over the style or other properties of the gesticulation. We propose to add such style-control input values $\mathbf{s}_t$ alongside the speech-feature inputs $\mathbf{a}_t$ in order to train a style-controllable gesture-generation system. By appending control vectors to each time frame, we allow control inputs to change over time with the same granularity as the output motion. In Sec. 4.2 we explore a few scalar control schemes that modify meaningful properties of the gesticulation such as gesture radius and height.

---

## 4. System setup and training

### 4.1. Training-data processing
For the experiments, we trained and tested our system on the Trinity Gesture Dataset, which is a large database of joint speech and gestures collected by Ferstl et al. [FM18]. The data consists of 244 minutes of motion capture and audio of one male actor speaking spontaneously on different topics. The actor's movements were captured with a 20-camera Vicon system and solved to a skeleton with 69 joints. The actor moved freely around the capture area, so gestures were generally performed while shifting stance or taking a few steps back and forth. The spontaneous setting caused a large number of speech disfluencies and fillers, but there are remarkably few silent pauses in the data despite its spontaneous nature.

To process the motion data, we initially synchronised audio and video and downsampled all recordings to a consistent rate of 60 fps. We then rotated the motion-capture joint angles to be expressed relative to a T-pose and transformed them to an exponential map representation, to obtain features without discontinuities. We then removed all the root- and lower-body motion, keeping only 15 upper-body joints, from the first spine joint up to and including the hands and head. Finger motion was removed due to poor data quality.

The audio signal was transformed to 27-channel mel-frequency power spectrograms. (We also experimented with MFCC features, but did not find any notable differences in training loss or subjective quality.) To obtain inputs and outputs, we further downsampled the data to three times as much material at 20 fps (using frames $t = 0, 3, 6, ...$, $t = 1, 4, 7, ...$, and $t = 2, 5, 8, ...$) and sliced it into 80 frame-long (4 s) time-series excerpts with 50% (2 s) overlap. This resulted in 20,665 samples of data, each with $80 \times 27$ speech features as input and $80 \times 45$ joint angle features as output. One session, *NaturalTalking_007*, was held out from training and cut into two parts: the first 4000 frames (200 s) for validation and network-tuning, and the last 8000 frames (400 s) for system evaluation, cut into 19 non-overlapping segments of equal length.

Finally, we augmented the data – but only for the proposed systems – with a mirrored version of the joint angles together with the unaltered speech. This is because the proposed systems are autoregressive and thus take past poses as part of the input when generating a new pose, while the other baseline systems utilise speech input exclusively. For those baseline systems, we found that our data augmentation resulted in only perfectly symmetric gestures being generated.

### 4.2. Style-control data
In order to demonstrate style control, we decided to focus on style-correlated aspects of the gesticulation that can be computed from pose sequences alone, without manual annotation. Specifically, since hand motion is central to speech-driven gestures, we studied control over various aspects of the motion of the wrist joints (whose positions we computed, in hip-centric coordinates, using forward kinematics). 

This joint position data was then used to calculate:
* The hand height (right hand only)
* The hand speed (sum of left and right hands)
* The gesticulation radius (the sum of the hand distances to the up-axis through the root node)

Each of these three quantities were then averaged using a four-second sliding window and the resulting, smoothed time-series used as an additional input $\mathbf{s}_t$ to train the style-controllable model. In addition, we also computed the correlation between right and left hand movements (mirrored along the $x$-axis) across 4 s sliding windows, to enable learning of control over the symmetry of generated gestures.

---

## 5. Evaluation
In this section we describe the experiments used to evaluate our proposed approach to motion generation. We stress that objective evaluation of gesture synthesis is generally difficult - many plausible motion candidates exist for a fixed speech input, so a direct comparison against held-out natural motion recordings is not guaranteed to be meaningful. Instead, we base our evaluation on an extensive subjective evaluation against the toplines and baselines. We have performed three perceptual evaluation studies, looking at *human-likeness and appropriateness of motion*, *effects of style control* and *full-body synthesis* (simultaneous gesturing and walking). To enable meaningful cross-comparisons, the human-likeness, appropriateness and style-control conditions were evaluated in the same user study, while the full-body synthesis was evaluated in a separate study.

All perceptual studies were carried out using online experiments on the Figure Eight crowdworker platform, with the highest-quality contributor setting and country origin set to English-speaking countries (US, Canada, UK, Ireland, Australia and New Zealand). In all experiments, raters were instructed to watch and listen to 18-second video clips of a gesticulating figure, and rate them on five-point scales according to given scoring criteria. Since finger motion was not included in the study due to insufficient capture accuracy in the training data, the figure was provided with lightly cupped hands, static after the wrist, in the generated videos.

### 5.1. Evaluation of human-likeness and appropriateness
In this experiment the goal was to compare two aspects of the systems: 1) to what degree the generated motion looked like the motion of a real human, and 2) to what degree the gestures matched the speech. Six conditions were included: the proposed MG systems, the three baseline systems LSTM, CVAE and ARP, and finally GT (ground truth recordings). BL (bottom-line) examples were also included, to filter out unreliable raters. Raters were instructed to wear headphones and sit in a quiet environment. 

Each stimulus was assessed by 40 independent crowdworkers, who were asked to rate the videos on a scale from 1 to 5 with respect to human-likeness (*“to what extent does the motion of the character look like the motion of a real human being”*) and appropriateness (*“to what extent does the motion match the audio”*), 5 being best. Other studies have found that many crowdworkers do not give gesture-rating tasks the attention they require [YKJ\*19, JKEB19]. As quality assurance, we employed strict rejection criteria: 
* (a) any rater that had given any of the bottom-line (BL) examples a human-likeness rating above 3, or
* (b) had given a GT stimulus a rating of 1 on either human-likeness or appropriateness were excluded from the study. 
* (c) Also, any ratings where the total time taken was less than 22 s or greater than 1200 s were discarded. 

Together, this removed 63% of the judgements. Out of these, 80% matched criterion (a), 29% matched (b) and 19% matched (c) (some judgements matched multiple rejection criteria). 

Mean ratings from the study show that the human-likeness for GT and MG were $4.08 \pm 0.12$ and $3.58 \pm 0.14$, respectively, and for appropriateness $4.18 \pm 0.12$ and $3.53 \pm 0.13$. A one-way ANOVA revealed main effects of *human-likeness* and *appropriateness*, and a post-hoc Tukey multiple comparison test identified a significant difference between GT and all other conditions. MG was rated significantly above CVAE ($p < 0.001$) and LSTM ($p < 0.005$) on *human-likeness* and above CVAE ($p < 0.001$), LSTM ($p < 0.005$) and ARP ($p < 0.02$) on *appropriateness*.

### 5.2. Evaluation of style control
We now turn to evaluate the style control, both subjectively and objectively. The subjective evaluation was carried out in the same experiment described in the previous section, using the same number of raters and rater-exclusion criteria. Five different systems were assessed, namely the proposed MG system without style control, MG-H (hand height control), MG-V (velocity control), MG-R (gesture radius control) and MG-S (gesture symmetry control). For each of the four style-control systems, three groups of five animations were generated, where each group had a constant low, mid or high value of the control-input, defined by the 15th, 50th and 85th percentile of the control signal values in the training data. This yielded a total of 60 controlled video stimuli.

Style control at different levels had a minor effect on the perceived naturalness of the systems. The only significant difference between MG and the style controlled variants was for MG-S in the 85% setting ($p < 0.05$).

The control of gesture radius is particularly distinct, with narrow distribution boxes compared to the offset between the control levels. Both hand height and symmetry control demonstrate an intriguing behaviour where the observed variance around the style control input value is significantly greater for the low control input than at the other two levels. We hypothesise this might be due to discrepancies between the control input and the contexts in which that control input value occurs in the training data. For instance, long stretches of low hand height are rare in the data, as low hand heights often are associated with wide swinging motions. Sustained periods of negative correlation between the left and right hand are similarly uncommon in the training material. As a consequence, feeding in a low control input produces motion with inherently greater variability.

### 5.3. Evaluation of full-body gestures
The subjective evaluation of the full-body synthesis contained three conditions: GT and the two MoGlow systems, FB-U (full-body motion from speech only) and FB-C (full-body motion also with controlled location and direction). 19 animations from each condition were used in the evaluation, together with 16 BL (bottom line) animations used for quality control purposes like before. Subjects were asked to rate the animations on a scale from 1 to 5 for *human-likeness*. 20 ratings were obtained for each stimulus, applying the same exclusion rules as before.

### 5.4. Discussion
The results confirm that we have successfully achieved our goal of enabling probabilistic speech-driven gesture generation that permits optional style control and compares favourably against previous methods in the literature. However, while evaluations found MG gesticulation to be quite human-like and a reasonable match for the speech, it is our subjective impression (reinforced by the user study) that the generated gestures are not as vivid or diverse as the original motion-capture recordings. We believe this to indicate overfitting. 

During network tuning, we found that providing the right model complexity (especially $K$ and $H$) was important for balancing stable gesture generation and perceived gesture quality. While underfitted models showed a great range of different behaviours (many of them unnatural) and sometimes got stuck in unnatural poses, overfitted models exhibited a reduced range of gestures, but those displayed were stable and followed the rhythm of the speech. We thus opted for a more stable gesture synthesis, with less vivid arm movements in our first experiment. The modified training scheme for the FB models was instituted as an attempt to strike a different balance between human-likeness and liveliness.

The speaker’s high gesture rate and low amount of pauses may have affected the study in several ways. On the one hand, it may have been beneficial for learning, as it gave the systems a large number of gestures to train on. On the other hand, it may have complicated the evaluation, where a speaker with more pauses and slower speaking rate might have been easier to assess.

---

## 6. Conclusions and future work
We have presented a speech-driven probabilistic gesture generation method based on normalising flows. Our system learns a non-deterministic mapping from continuous speech features to arbitrary movements without requiring predefined gesture units. This leads to a diverse and natural gesture repertoire that respects speech rhythm. Furthermore, our architecture incorporates optional continuous style-control inputs, enabling automatic manipulation of key motion attributes (such as hand height, speed, spatial range, and symmetry) during execution without degradation of naturalness. Finally, we demonstrated that our framework scales from isolated upper-body gestures to unified full-body synthesis including multi-directional locomotion.

Future research goals include:
1. Broadening the gesture repertoire, including towards gestures driven not only by acoustics but also by semantic content like in [KJvW\*20].
2. Extending the model to cross-speaker synthesis, including developing speaker-independent features and assessing their transferability.
3. Developing and validating the style control for expressions at higher degrees of abstraction, such as emotion and character personality.

We additionally aim to unify the style models into a single model with optional inputs for controlling multiple styles simultaneously.