import csv

punctuation_marks = ".,!?-_:;'\"()"

def clean_message(message):
    message = message.lower()

    clean_text = ""
    for char in message:
        if char not in punctuation_marks:
            clean_text += char

    words = clean_text.split()
    return words


class SpamFilter:

    def __init__(self):

        self.spam_words = {}
        self.ham_words = {}

        self.spam_messages = 0
        self.ham_messages = 0

        self.total_spam_words = 0
        self.total_ham_words = 0

    def train(self, filename):
        try:
            file = open(filename, "r")
        except FileNotFoundError:
            print("Could not find training file:", filename)
            return

        reader = csv.reader(file)
        next(reader) 
        for row in reader:
            label = row[0]
            message = row[1]
            words = clean_message(message)

            if label == "spam":
                self.spam_messages += 1
                for word in words:
                    self.total_spam_words += 1
                    if word in self.spam_words:
                        self.spam_words[word] += 1
                    else:
                        self.spam_words[word] = 1
            else:
                self.ham_messages += 1
                for word in words:
                    self.total_ham_words += 1
                    if word in self.ham_words:
                        self.ham_words[word] += 1
                    else:
                        self.ham_words[word] = 1

        file.close()
        print("Training done!")
        print("Spam messages seen:", self.spam_messages)
        print("Ham messages seen:", self.ham_messages)

    def predict(self, message):
        words = clean_message(message)

        total_messages = self.spam_messages + self.ham_messages

        
        spam_chance = self.spam_messages / total_messages
        ham_chance = self.ham_messages / total_messages

        all_words = list(self.spam_words.keys()) + list(self.ham_words.keys())
        vocab_size = len(set(all_words))

        for word in words:
            spam_word_count = self.spam_words.get(word, 0)
            ham_word_count = self.ham_words.get(word, 0)

           
            spam_chance = spam_chance * (spam_word_count + 1) / (self.total_spam_words + vocab_size)
            ham_chance = ham_chance * (ham_word_count + 1) / (self.total_ham_words + vocab_size)

        if spam_chance > ham_chance:
            return "spam"
        else:
            return "ham"


def test_accuracy(filter_model, filename):
    try:
        file = open(filename, "r")
    except FileNotFoundError:
        print("Could not find test file:", filename)
        return

    reader = csv.reader(file)
    next(reader)

    total = 0
    correct = 0

    for row in reader:
        actual_label = row[0]
        message = row[1]
        guess = filter_model.predict(message)

        total += 1
        if guess == actual_label:
            correct += 1

    file.close()

    accuracy = (correct / total) * 100
    print(f"Accuracy on test data: {accuracy:.2f}%  ({correct}/{total} correct)")


my_filter = SpamFilter()

print("=== Spam Message Classifier (Naive Bayes from scratch) ===")
print()

my_filter.train("spam_dataset.csv")
print()
test_accuracy(my_filter, "test_dataset.csv")

print()
print("Now you can test your own messages!")
print("Type 'quit' to exit.")
print()

while True:
    user_message = input("Enter a message: ")

    if user_message.lower() == "quit":
        print("Bye!")
        break

    result = my_filter.predict(user_message)

    if result == "spam":
        print("Prediction: SPAM 🚫")
    else:
        print("Prediction: HAM (normal message) ✅")

    print()
