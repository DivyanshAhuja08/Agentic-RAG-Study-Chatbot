"""Build the public demo indexes offline once MiniLM is cached."""
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

NOTES = {
    "machine_learning": [
        "Supervised learning uses labeled examples. A regression model predicts a number such as a delivery time. A classification model predicts a category such as delayed or on time.",
        "Unsupervised learning looks for structure in unlabeled examples. Clustering can group shops with similar sales patterns without predefined shop types.",
        "Overfitting happens when a model fits training details that do not generalize. A large gap between high training accuracy and low validation accuracy is a warning sign. Try a simpler model or stronger regularization.",
        "Use training data to fit parameters, validation data to choose settings, and a held-out test set for final evaluation. Fit preprocessing steps on training data alone to avoid leakage.",
        "Precision is the fraction of predicted positives that are correct. Recall is the fraction of actual positives detected. Finding 8 of 10 relevant items among 20 results gives 40% precision and 80% recall.",
    ],
    "python": [
        "A Python list is a mutable ordered sequence. For example, scores = [7, 9] followed by scores.append(10) adds a third score. A tuple such as point = (3, 4) is an immutable sequence. Its elements cannot be reassigned. Both support indexing and slicing.",
        "A dictionary maps unique hashable keys to values. With counts = {'blue': 2}, counts['blue'] returns 2. Use counts.get('red', 0) to supply a default for a missing key.",
        "A for loop iterates over items. A list comprehension builds a list from an iterable. For example, [x*x for x in range(4)] produces [0, 1, 4, 9] because the upper bound is excluded.",
        "Define a function with def. For example, def double(n): return 2*n defines a function that returns 8 for double(4). A function that finishes without a return value returns None.",
        "A set stores distinct hashable items. Use set(values) to remove duplicates when order does not matter. The & operator finds the intersection of two sets and | finds their union.",
    ],
    "data_visualization": [
        "Use a scatter plot to examine the relationship between two numerical variables. Each point represents one observation, such as a trip's distance and duration. Look for clusters, trends and outliers. Association alone does not establish causation.",
        "A bar chart compares values across categories. Start the value axis at zero because the bar length represents magnitude. Sort unordered categories by value to make rankings easy to read.",
        "A line chart shows change over an ordered axis such as time. Plot dates in chronological order and space them according to elapsed time. Mark missing intervals so gaps are clear.",
        "A histogram groups numerical measurements into intervals called bins. The count in each bin shows how many observations fall in that interval. Bin width can reveal or hide peaks. A bar chart instead compares distinct categories.",
        "A box plot summarizes a distribution. The box extends from the first to the third quartile, and the line inside marks the median. Comparing boxes helps reveal differences in spread and center.",
    ],
}

if __name__ == "__main__":
    output = Path("demo_vectors")
    output.mkdir(exist_ok=True)
    model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    for subject, notes in NOTES.items():
        store = InMemoryVectorStore(model)
        store.add_texts(notes, ids=[f"{subject}-{i}" for i in range(len(notes))])
        store.dump(str(output / f"{subject}.json"))
