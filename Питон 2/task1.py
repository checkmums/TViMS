import os
import random
import re
import math

SEED = 42
random.seed(SEED)

DATA_FOLDER = "data"

def prepare_email(text):
    words = re.findall(r"[^\W_]+", text.lower()) #найди подряд идущие буквы или цифры
    return set(words)

def load_emails(folder):
    emails = []

    for filename in sorted(os.listdir(folder)):
        path = os.path.join(folder, filename)

        if os.path.isfile(path) and filename != "cmds":
            with open(path, "r", encoding="utf-8", errors="ignore") as file:
                emails.append(file.read())

    return emails

def split_data(emails, train_ratio=0.8):
    emails = emails.copy()
    random.shuffle(emails)

    border = int(len(emails) * train_ratio)
    train = emails[:border]
    test = emails[border:]

    return train, test

def count_words(emails):
    counts = {}

    for email in emails:
        words = prepare_email(email)

        for word in words:
            if word not in counts:
                counts[word] = 0

            counts[word] += 1

    return counts

def word_probability(word, word_counts, email_count):
    count = word_counts.get(word, 0)
    return (count + 1) / (email_count + 2)

def classify(email):
    words = prepare_email(email)

    spam_count = len(spam_train)
    ham_count = len(ham_train)
    total = spam_count + ham_count

    p_spam = spam_count / total
    p_ham = ham_count / total

    spam_score = math.log(p_spam)
    ham_score = math.log(p_ham)

    for word in words:
        p_word_spam = word_probability(word, spam_word_counts, spam_count)
        p_word_ham = word_probability(word, ham_word_counts, ham_count)

        spam_score += math.log(p_word_spam)
        ham_score += math.log(p_word_ham)

    if spam_score > ham_score:
        return "spam"

    return "ham"

def test_model():
    correct_spam = 0
    correct_ham = 0

    for email in spam_test:
        if classify(email) == "spam":
            correct_spam += 1

    for email in ham_test:
        if classify(email) == "ham":
            correct_ham += 1

    total_correct = correct_spam + correct_ham
    total_test = len(spam_test) + len(ham_test)

    accuracy = total_correct / total_test
    sensitivity = correct_spam / len(spam_test)
    specificity = correct_ham / len(ham_test)

    tp = correct_spam
    fp = len(ham_test) - correct_ham
    tn = correct_ham
    fn = len(spam_test) - correct_spam

    return accuracy, sensitivity, specificity, tp, fp, tn, fn

spam_emails = load_emails("data/spam_2")
ham_emails = load_emails("data/easy_ham_2")

spam_train, spam_test = split_data(spam_emails)
ham_train, ham_test = split_data(ham_emails)

spam_word_counts = count_words(spam_train)
ham_word_counts = count_words(ham_train)

accuracy, sensitivity, specificity, tp, fp, tn, fn = test_model()

print()
print("Всего писем:", len(spam_emails) + len(ham_emails))
print("Обучающих писем:", len(spam_train) + len(ham_train))
print("Тестовых писем:", len(spam_test) + len(ham_test))
print()
print("Accuracy:", round(accuracy, 4))
print("Sensitivity:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))
# Accuracy — доля всех правильных ответов; Sensitivity — доля найденного спама среди всех спам-писем; Specificity — доля верно распознанных обычных писем среди всех обычных.
print()
print("Матрица ошибок:")
print("TP =", tp, " FP =", fp)
print("FN =", fn, " TN =", tn)
# TP — спам распознан верно; FP — обычное письмо принято за спам; FN — спам принят за обычное письмо; TN — обычное письмо распознано верно.

word = "free"
p_word_spam = word_probability(word, spam_word_counts, len(spam_train))
p_word_ham = word_probability(word, ham_word_counts, len(ham_train))

print()
print("Spam", spam_word_counts.get(word, 0), "из", len(spam_train))
print("Ham", ham_word_counts.get(word, 0), "из", len(ham_train))
print(f"P Spam:", round(p_word_spam, 4))
print(f"P Ham:", round(p_word_ham, 4))
