# Ch 2: Winnowing + K-gram + Jaccard Coefficient for Plagiarism Detection

**Source**: E. Y. Puspaningrum, B. Nugroho, A. Setiawan, N. Hariyanti, "Detection of Text Similarity for Indication Plagiarism Using Winnowing Algorithm Based K-gram and Jaccard Coefficient", J. Phys.: Conf. Ser. 1569 (2020) 022044.

## Core Idea

Detect plagiarism by reducing a document to a compact set of hash "fingerprints" via Winnowing (preprocess → k-gram → hash → window → pick min hash per window), then measure document similarity by the Jaccard coefficient of the two fingerprint sets. K-gram/window sizes are the tunable knobs that control the similarity percentage.

## Frameworks Introduced

- **Winnowing Algorithm**: document-fingerprint method. Summarize a document into a small group of hash values (fingerprints) that can be efficiently matched to find copied segments in large document sets. Use when detecting verbatim copy-paste and reworded/relocated text plagiarism quickly.
- **K-gram Method**: break a word/sentence into consecutive sequences of k characters (n-grams), producing overlapping character-level tokens. Use to make matching robust to vocabulary changes at the character level (the basis for hashing).
- **Jaccard Coefficient**: `similarity = |A ∩ B| / |A ∪ B| × 100%` over the two fingerprint sets. Use to turn fingerprint overlap into a similarity percentage. Good for no-rewrite and low-obfuscation plagiarism; gives high precision.
- **Fingerprint selection rule**: within each window, pick the smallest hash value; on ties pick the value to the right. This is the core Winnowing selection heuristic.

## Key Concepts

- **Plagiarism detection**: identifying documents that may be traced from source documents by analyzing the level of similarity between texts.
- **Fingerprint**: the selected set of hash values representing a document; basis for comparing text data.
- **Case folding**: converting all capital letters to lowercase (preprocessing).
- **Tokenizing**: cutting the input string into meaningful tokens (words, symbols, punctuation).
- **Filtering / stop-word process**: removing terms judged to have no meaning or that are irrelevant.
- **Stemming**: transforming words into their root form (e.g., Indonesian Porter stemmer).
- **Hashing**: converting each k-gram into a numeric value using the ASCII table.
- **Windowing**: grouping hash values into windows of size w.

## Mental Models

- Think of **Winnowing as lossy fingerprinting**: you keep only the smallest hash per window, so matching is fast but you trade away completeness for efficiency.
- Think of **k-gram as the resolution knob**: small k matches tiny common character sequences (high similarity, noisy); large k requires longer exact substrings (lower similarity, stricter).
- Think of **Jaccard as overlap ratio**: the fraction of fingerprints shared between two documents — not how much they "point the same direction" (contrast with cosine).
- The system is a **staged pipeline**: each stage's output (preprocess → grams → hashes → windows → fingerprints → percentage) feeds the next; order matters.

## Anti-patterns

- **Picking too small a k-gram**: the smaller the k, the more often common characters recur, inflating similarity and producing irrelevant matches (the paper: low k does NOT guarantee accuracy).
- **Picking too large a k-gram**: high k drops the similarity percentage (observed: k=2 → ~40%, k=10 → ~11%), potentially missing genuine copied content with light edits.
- **Assuming detection = proof**: Winnowing cannot provide guarantees or evidence of plagiarism — treat its output as an *indication*, not proof, and require further manual checking.
- **Feeding dirty input**: the algorithm needs a text file without writing errors; typos change hashes and break matching (preprocessing must still catch remaining syntax formats).

## Code Examples

The paper is conceptual (no full code); the pipeline stages are:

```text
Text Pre-processing          (case folding → tokenizing → filtering → stemming)
        ↓
K-gram process              (grouping characters into n-grams, e.g. k=3)
        ↓
Hashing process             (convert each gram to a value via ASCII table)
        ↓
Fingerprint process         (per window, take smallest hash; tie → rightmost)
        ↓
Jaccard coefficient         (similarity % = |A∩B| / |A∪B|)
```

Hash computation (per the paper, ASCII-based):

```python
# hash of a k-gram = concatenated ASCII codes of its k characters
# e.g. "inf" -> ord('i')=105, ord('n')=110, ord('f')=102 -> 105110102
def hash_gram(gram):
    return int("".join(str(ord(c)) for c in gram))
```

- **What it demonstrates**: fingerprint reduction — grams collapse into compact numeric values that windows then filter down to the document's fingerprint set.

## Reference Tables

**Worked example** (paper Tables 2–5, k=3, window=5, data words "teknik"/"informatika"):

| Stage | Testing data | Comparison data |
|---|---|---|
| K-gram (k=3) | `[tek],[ekn],[kni],[nik],[ik ]...` | `[inf],[nfo],[for],[orm],[rma],[mat],[ati],[tik],[ika]...` |
| Hashing | `[4889],[4388],[4617],[4697],[4454],[4149],[1892],[4542],[4683],[4452],[4789],[4855],[4622],[4293],[4913],[4519]` | `[4542],[4683],[4452],[4789],[4855],[4622],[4293],[4913],[4519]...` |
| Windowing (w=5) | overlapping 5-groups of hashes | overlapping 5-groups of hashes |
| Fingerprint | `4388, 4149, 1892, 4452, 4293` | `4452, 4293, 4388, 1892, 1907` |

**Jaccard result** (paper Step 6): test vs comparison = 40% similarity for one pairing, 33% for another → "comparative data that have similarities with test data by 40%".

**Sensitivity to k (paper Table 6 — average similarity across window sizes 2,3,4,5,8,9,10):**

| k-gram | Average similarity % |
|---|---|
| 2 | 40.023 |
| 3 | 23.898 |
| 4 | 14.307 |
| 5 | 14.085 |
| 8 | 11.901 |
| 9 | 11.517 |
| 10 | 11.229 |

## Key Takeaways

1. Winnowing = preprocess → k-gram → hash → window → smallest-hash fingerprint → Jaccard similarity.
2. Fingerprinting makes plagiarism detection fast; it's an *indication* method, not proof.
3. k-gram size is inversely related to similarity: small k → high similarity (noisy), large k → low similarity (strict).
4. Window size also changes the percentage — tune both together per corpus.
5. Effective textually for copy-paste and relocated-word plagiarism; preprocessing quality (folding, stemming, filtering) matters.
6. Requires clean text input; typos/errors break the hashes.

## Connects To

- **Ch 1 (Word frequency + cosine)**: shares preprocessing (folding, stopwords) and the same similarity goal; differs by using character-level grams + Jaccard instead of word-level vectors + cosine.
- **Ch 3 (KNN topic detection)**: both use a staged pipeline and token-level representation; Jaccard (Ch 2) vs inner-product cosine (Ch 3) are alternative similarity scoring choices.
- **Rabin-Karp**: the paper positions Winnowing against Rabin-Karp (hash-based substring matching) — same hashing family.
