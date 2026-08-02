# Ch 1: Word Frequency + Cosine Similarity Text Similarity in Python

**Source**: A. F. AlShammari, "Implementation of Text Similarity using Word Frequency and Cosine Similarity in Python", IJCA Vol 185 No 36, Oct 2023.

## Core Idea

Measure similarity between two texts with a pure-Python, six-step pipeline: preprocess → tokenize → bag of words → word frequency → cosine similarity → score. Word frequency gives word importance; cosine similarity gives the similarity percentage. No third-party libraries required.

## Frameworks Introduced

- **Six-step Text Similarity Pipeline**: preprocessing → list of words → bag of words → word frequency → cosine similarity → print similarity score. Use when you need a minimal, dependency-free implementation for teaching or constrained environments.
- **Cosine Similarity**: `cos(θ) = (Σ ai·bi) / (√Σai² · √Σbi²)`. Measures the angle between two term-frequency vectors; range 0–1. Use when you need a magnitude-invariant similarity between two documents (the most widely used method for its simplicity and efficiency). Score of 1 = identical, 0 = unrelated.
- **Word Frequency weighting**: `freq(wi) = Nwi / Nw` — occurrences of word wi divided by total words in text. Use to weight term importance before computing similarity; it is the baseline that TF-IDF later improved upon (Sparck-Jones IDF, Salton TF-IDF).
- **Bag of Words (BoW)**: the set of unique words in a text. Use as the vocabulary basis for both the word-frequency map and the vector space.

## Key Concepts

- **Text Similarity**: process of measuring similarity between texts to show if they are similar or not.
- **Vector Space Model (VSM)**: representing text as a vector of weights, `Text = (w1, w2, …, wn)`, enabling numerical calculation on text (Salton, Wong & Yang 1975).
- **Preprocessing**: cleaning raw text of unwanted characters and words (punctuation, stopwords, case normalization).
- **Tokenization**: splitting text into a list of words.
- **Euclidean distance**: direct distance between two points — baseline distance metric.
- **Manhattan distance**: sum of horizontal + vertical distances between two points.
- **Jaccard distance**: number of intersection items divided by number of union items.
- **TF-IDF**: term frequency × inverse document frequency; the most widely used weighting method in IR (historical context).

## Mental Models

- Think of **cosine similarity as the angle, not the length**: it ignores document length, so it measures *direction* of the text in vector space.
- Think of **word frequency as importance signal**: the more a word occurs, the more it matters to the text's identity (the insight Luhn used for summarization in 1958).
- Think of **VSM as translating prose into arithmetic**: once text is a vector, similarity becomes plain vector math.
- When choosing a metric, use cosine for text direction, Jaccard for set overlap, Euclidean/Manhattan when raw coordinate distance matters.

## Anti-patterns

- **Skipping preprocessing**: punctuation and stopwords ("the", "is", "are") inflate frequency counts and skew the cosine score.
- **Not lowercasing first**: "Text" and "text" count as different words, deflating true similarity.
- **Comparing raw word counts instead of frequencies**: document length differences dominate the score; normalize by total word count.
- **Using a naive manual stopword list**: it misses domain-specific noise words; a curated or data-driven list is safer (acknowledged limitation).

## Code Examples

The full pipeline, preserved from the paper (pure standard library):

```python
import math

raw_text = "YOUR TEXT HERE"

# 1. Preprocessing: lower case
text = raw_text.lower()

# 1.2 Removing punctuation
letters = "abcdefghijklmnopqrstuvwxyz"
for c in text:
    if (c not in letters):
        text = text.replace(c, " ")

# 1.3 Removing stopwords
stopwords = ["i", "am", "is", "are", "we", "he", "she", "it", "the",
             "they", "that", "this", ...]
for word in text:
    if (word in stopwords):
        text = text.replace(word, "")

# 2. List of words
words = text.split()

# 3. Bag of words
bag_of_words = set(words)

# 4. Word frequency
Nw = len(words)
freq = {}
for word in bag_of_words:
    freq[word] = words.count(word) / Nw

# 5. Cosine similarity
def dot(vector1, vector2):
    sum = 0
    for key in vector1:
        if key in vector2:
            sum += vector1[key] * vector2[key]
    return sum

def norm(vector):
    sum = 0
    for key in vector:
        sum += vector[key]**2
    return math.sqrt(sum)

value1 = dot(freq1, freq2)
value2 = norm(freq1) * norm(freq2)
cosine = value1 / value2

# 6. Print similarity score
print("Similarity Score = ", cosine)
```

- **What it demonstrates**: the entire similarity computation with no external libraries — the paper's design goal.

## Reference Tables

**Methods of text similarity** (paper Fig. 3):

| Method | What it measures | Notes |
|---|---|---|
| Euclidean distance | direct distance between two points | magnitude-based |
| Manhattan distance | sum of horizontal + vertical distances | grid-path distance |
| Jaccard distance | intersection ÷ union | set-based, good for token overlap |
| Cosine similarity | angle between vectors | scale-invariant, most used |

**Cosine similarity semantics** (paper Fig. 10):

| cos(θ) value | Meaning |
|---|---|
| 1 | texts are similar |
| 0 | texts are not similar |

**Worked example** (paper results section): two Wikipedia texts → common words included `based`, `content`, `document`, `extracted`, `extraction`, `original`, `summarization`, `summary`, `text`, `video`. Resulting score `Similarity Score = 0.3467255099` ≈ 35% similarity. The 2×2 cosine matrix: `[[1, 0.3467], [0.3467, 1]]`.

## Key Takeaways

1. Text similarity in Python needs only `math` — preprocess, tokenize, bag-of-words, frequency, cosine, score.
2. Always normalize (lowercase + strip punctuation + stopwords) before counting words or the score is meaningless.
3. Normalize word counts by total word count (frequency), never compare raw counts.
4. Cosine similarity outputs a 0–1 percentage-like value that is scale-invariant.
5. The same frequency-weighting idea underpins TF-IDF, the industry-standard weighting method.
6. Similarity methods each have trade-offs: cosine for direction, Jaccard for set overlap, Euclidean/Manhattan for distances.

## Connects To

- **Ch 2 (Winnowing/K-gram/Jaccard)**: same preprocessing family (folding, stopwords) but extends token matching from whole words to character n-grams, and swaps cosine for Jaccard set overlap.
- **Ch 3 (KNN topic detection)**: also uses TF-IDF vectors and inner-product (cosine-style) similarity — the shared VSM foundation.
- **Vector Space Model / TF-IDF**: Salton's lineage (SMART, VSM, TF-IDF) directly precedes this work.
