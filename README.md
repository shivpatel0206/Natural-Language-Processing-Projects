Assignment 1 – Text Classification (Feature Engineering & ML Pipeline)

Built a complete text classification pipeline to explore standard machine learning workflows for natural language data. The project involved designing and implementing end-to-end processing steps including data loading, 
text cleaning, tokenization, feature extraction, model training, validation, and evaluation. Emphasis was placed on understanding how different preprocessing choices and feature representations affect downstream model 
performance, rather than relying on fixed or predefined solutions. The workflow demonstrated practical experience in constructing reproducible ML pipelines and experimenting with variations in data splits, parameter
initialization, and feature design to analyze their impact on classification outcomes.



Assignment 2 – Neural Networks from Scratch & Word2Vec Embeddings

Developed and analyzed neural network models at both theoretical and implementation levels. Implemented a Multi-Layer Perceptron (MLP) from scratch using NumPy, including forward propagation, backpropagation, minibatch
gradient descent, and an AdaGrad optimization algorithm. The same architecture was then re-implemented using TensorFlow to validate correctness and compare framework-based vs. manual implementations. Also derived the
mathematical foundations of Word2Vec, including gradients for sigmoid activation, softmax cross-entropy loss in skip-gram models, and negative sampling formulations. Extended these derivations to both center and context 
word vectors across varying context window sizes. On the implementation side, built a full Word2Vec pipeline including text preprocessing, tokenization, and generation of positive/negative training samples. 
Trained skip-gram embeddings using TensorFlow and evaluated learned representations using cosine similarity and k-nearest neighbors retrieval to identify semantically related words. This project combined theoretical 
derivation with full end-to-end model implementation for distributed word representations.



Assignment 3 – Language Modeling: N-Gram Models and RNNs

Implemented and compared classical and neural language modeling approaches. Began with extensive text preprocessing, including cleaning raw text by removing punctuation, URLs, numbers, and applying tokenization and 
normalization. Built unigram and bigram frequency models and implemented a baseline bigram language model for next-word prediction. Extended the statistical models by implementing smoothing techniques including 
Good-Turing smoothing using frequency-of-frequencies estimation, and Kneser-Ney smoothing based on continuation probability and discounted likelihood estimation. Evaluated language models using perplexity and implemented 
functions to compare model performance across different smoothing strategies. In parallel, developed a Recurrent Neural Network (RNN) language model using TensorFlow/PyTorch. The model pipeline included token-to-feature 
conversion, batch padding for variable-length sequences, embedding layers, recurrent hidden states, and a final softmax output layer for next-word prediction. Implemented sequence-to-sequence loss functions and evaluated 
model performance using perplexity metrics. The trained RNN was then used to generate next-word predictions on held-out sentences, directly comparing neural predictions against classical n-gram baselines.



Assignment 4 – Neural Machine Translation with Sequence-to-Sequence Models

Built a complete neural machine translation system using the IWSLT 2017 English–French dataset. Developed a full preprocessing pipeline including tokenization, vocabulary construction with unknown-word handling, and
conversion of text into integer token sequences with special tokens for padding, start, and end of sentence markers. Implemented sequence-to-sequence models using recurrent neural networks, including both GRU/LSTM-based 
encoder-decoder architectures. The encoder compressed variable-length input sequences into context vectors, while the decoder generated output translations using teacher forcing and cross-entropy loss with padding masking.
Extended the base architecture by implementing an attention-based seq2seq model using Bahdanau attention, enabling dynamic alignment between source and target sequences at each decoding step. Trained both models using 
Adam optimization, evaluated performance using BLEU scores, and analyzed outputs qualitatively across multiple test samples. The final evaluation compared vanilla seq2seq performance against attention-based models, 
highlighting improvements in handling long-range dependencies, word reordering, and translation quality. Error analysis identified common failure cases such as repetition, omission, and syntactic distortion, particularly 
in longer sequences.




Final Project – Mechanistic Interpretability of GPT-2 Under Syntactic Perturbation

Conducted a mechanistic interpretability study on GPT-2 Small to analyze how syntactic structure is encoded in transformer language models. Trained and compared two GPT-2 models on datasets with different word order 
structures: standard Subject-Verb-Object (SVO) and syntactically perturbed Subject-Object-Verb (SOV).

To establish behavioral baselines, trained Laplace-smoothed trigram models on both datasets and evaluated perplexity across models. Results showed that surface-level performance remained nearly identical across 
syntactic variations, suggesting that perplexity alone does not capture differences in internal representation or computation.

Performed in-depth interpretability analysis using multiple techniques. Logit lens probing was used to trace token-level predictions across layers, revealing similar output tendencies at verb positions regardless of 
syntactic structure. Attention pattern analysis showed that models trained on natural language developed localized object-to-verb attention circuits, while models trained on altered syntax exhibited more diffuse 
attention distributions across layers.

Direct Logit Attribution further revealed that models trained on natural word order formed highly efficient predictive hubs concentrated in specific attention heads, particularly in mid-layer representations. 
In contrast, models trained on perturbed syntax distributed predictive responsibility more evenly across layers, resulting in less centralized and less efficient internal computation. These findings demonstrate
that structurally similar outputs can arise from fundamentally different internal reasoning mechanisms.





