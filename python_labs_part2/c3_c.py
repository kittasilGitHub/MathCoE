import numpy as np
import matplotlib.pyplot as plt

docs = ["python code for chip design and python simulation",
        "chip design uses python scripts and simulation tools",
        "the cat sat on the mat and the cat slept",
        "linear algebra and vectors for machine learning",
        "python vectors and matrices for machine learning code",
        "the dog sat on the mat"]
STOP = {"the", "and", "for", "on"}

def rank(query, method):
    words = lambda t: [w for w in t.split() if not (method == "stop" and w in STOP)]
    vocab = sorted({w for d in docs + [query] for w in words(d)})
    bow = lambda t: np.array([words(t).count(w) for w in vocab], float)
    D = np.array([bow(d) for d in docs]); q = bow(query)
    if method in ("tfidf", "stop"):                    # น้ำหนัก idf = log(N / df)
        df = np.maximum((D > 0).sum(0), 1)
        idf = np.log(len(docs) / df); D, q = D * idf, q * idf
    score = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
    return score

for query in ("python code for machine learning", "the python code for the machine"):
    print("query:", query)
    for m in ("bow", "tfidf", "stop"):
        s = rank(query, m)
        print(f"  {m:5s} best doc = {np.argmax(s)}  scores = {s.round(2)}")

# เมทริกซ์ความคล้ายระหว่างเอกสารทุกคู่ (BoW, ทำให้เป็นหนึ่งหน่วยก่อน)
vocab = sorted({w for d in docs for w in d.split()})
D = np.array([[d.split().count(w) for w in vocab] for d in docs], float)
Dn = D / np.linalg.norm(D, axis=1, keepdims=True); S = Dn @ Dn.T
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
im = ax[0].imshow(S, vmin=0, vmax=1, cmap="viridis")
ax[0].set_title("document-document cosine (BoW)")
ax[0].set_xlabel("doc"); ax[0].set_ylabel("doc"); fig.colorbar(im, ax=ax[0], fraction=0.046)
x = np.arange(6); q2 = "the python code for the machine"
for k, (m, lab) in enumerate((("bow", "BoW"), ("tfidf", "TF-IDF"), ("stop", "TF-IDF + no stopwords"))):
    ax[1].bar(x + (k - 1) * 0.27, rank(q2, m), 0.27, label=lab)
ax[1].set_xlabel("doc"); ax[1].set_ylabel("cosine with query"); ax[1].set_ylim(0, 0.78); ax[1].legend(fontsize=7, loc="upper left")
ax[1].set_title('query: "' + q2 + '"', fontsize=9)
plt.tight_layout(); plt.show()
