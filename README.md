# Spam Message Classifier (Naive Bayes from Scratch)

A simple spam vs ham (normal message) classifier built using the
Naive Bayes algorithm, implemented from scratch in pure Python
(no external ML libraries like scikit-learn or pandas).

## How it works

1. The program reads `spam_dataset.csv`, which contains messages
   labeled as either "spam" or "ham".
2. For each word, it counts how many times it appears in spam
   messages vs ham messages, and stores these counts in dictionaries.
3. When given a new message, it calculates the probability that the
   message is spam vs ham using Bayes' theorem, multiplying together
   the probability of each word appearing given the class.
4. Laplace (+1) smoothing is used so that unseen words don't cause
   the probability to become zero.
5. The class with the higher probability is returned as the prediction.

## Files

- `spam_classifier.py` - main program (training, testing, and interactive prediction)
- `spam_dataset.csv` - training data (40 labeled messages)
- `test_dataset.csv` - test data (10 labeled messages) used to check accuracy

## How to run

```
python spam_classifier.py
```

It will:
- Train on `spam_dataset.csv`
- Print the accuracy on `test_dataset.csv`
- Let you type your own messages to test the classifier (type "quit" to stop)

## Possible improvements

- Add more training data for better accuracy
- Try a real dataset like the SMS Spam Collection dataset from Kaggle
- Add a confusion matrix (true positives, false positives, etc.)
- Build a simple GUI using PyQt5 for entering messages
