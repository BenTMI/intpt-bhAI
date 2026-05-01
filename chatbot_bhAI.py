import tkinter as tk
from datetime import datetime
import threading
import time
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# =========================
# TRAINING DATA
# =========================
training_sentences = [
    "reset my password","forgot my password","change password",
    "how to reset password","password problem",

    "cannot login","login failed","account locked","account issue",
    "can't sign in","login problem",

    "wifi not working","no internet","connection problem","slow internet",
    "internet is down","wifi issue",

    "computer is slow","laptop lagging","system is freezing",
    "pc is slow","slow performance",

    "virus detected","malware issue","phishing email","scam message",
    "is this email safe","suspicious link",

    "printer not working","cannot print","printer offline",
    "printer error","print problem",

    "deleted file recovery","recover lost files","restore files",
    "i deleted my file","how to recover files",

    "email not working","cannot send email","email login issue",
    "email problem","can't access email",

    "what are office hours","when is IT open","IT schedule",
    "what time does IT open","IT working hours"
]

training_labels = [
    "password","password","password","password","password",

    "account","account","account","account","account","account",

    "internet","internet","internet","internet","internet","internet",

    "performance","performance","performance","performance","performance",

    "security","security","security","security","security","security",

    "printer","printer","printer","printer","printer",

    "recovery","recovery","recovery","recovery","recovery",

    "email","email","email","email","email",

    "hours","hours","hours","hours","hours"
]

responses = {
    "password": "You can reset your password using the IT portal.",
    "account": "Please check your login details or contact IT support.",
    "internet": "Try restarting your router or reconnecting to WiFi.",
    "performance": "Close unused apps or restart your device.",
    "security": "Avoid suspicious links and run an antivirus scan.",
    "printer": "Check printer connection, paper, and restart it.",
    "recovery": "Check the recycle bin or contact IT for recovery.",
    "email": "Verify your internet and login credentials.",
    "hours": "IT office hours are from 8 AM to 5 PM."
}

intent_questions = {
    "password": "How do I reset my password?",
    "account": "Why can't I log into my account?",
    "internet": "Why is my WiFi not working?",
    "performance": "Why is my computer slow?",
    "security": "I received a suspicious email, what should I do?",
    "printer": "Why is the printer not working?",
    "recovery": "How can I recover deleted files?",
    "email": "Why is my email not working?",
    "hours": "What are the IT office hours?"
}

# =========================
# MODEL
# =========================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_sentences)

model = MultinomialNB()
model.fit(X, training_labels)

# =========================
# GUI SETUP
# =========================
window = tk.Tk()
window.title("AI IT Helpdesk Chatbot")
window.geometry("500x600")

chat_log = tk.Text(window, state=tk.DISABLED, wrap=tk.WORD)
chat_log.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

chat_log.tag_config("user", foreground="green", justify="right")
chat_log.tag_config("bot", foreground="blue", justify="left")
chat_log.tag_config("time", foreground="gray", justify="center")

entry = tk.Entry(window)
entry.pack(padx=10, pady=5, fill=tk.X)

button_frame = tk.Frame(window)
button_frame.pack(pady=5)

suggestion_buttons = []

# =========================
# FUNCTIONS
# =========================

def is_greeting(text):
    return any(word in text for word in ["hello", "hi", "hey"])


def display_message(sender, message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    chat_log.config(state=tk.NORMAL)

    if sender == "You":
        chat_log.insert(tk.END, f"{message.rjust(60)}\n", "user")
        chat_log.insert(tk.END, f"{timestamp.rjust(60)}\n\n", "time")
    else:
        chat_log.insert(tk.END, f"Bot: {message}\n", "bot")
        chat_log.insert(tk.END, f"{timestamp}\n\n", "time")

    chat_log.config(state=tk.DISABLED)
    chat_log.see(tk.END)


def clear_buttons():
    for btn in suggestion_buttons:
        btn.destroy()
    suggestion_buttons.clear()


def bot_typing(callback):
    display_message("Bot", "Typing...")

    def delayed():
        time.sleep(1)
        callback()

    threading.Thread(target=delayed).start()


def handle_selection(intent):
    clear_buttons()

    def reply():
        display_message("Bot", responses[intent])

    bot_typing(reply)


def send_message(event=None):
    user_input = entry.get().lower()
    entry.delete(0, tk.END)

    if not user_input.strip():
        return

    display_message("You", user_input)

    # =========================
    # GREETING HANDLING (natural + random)
    # =========================
    if is_greeting(user_input):
        clear_buttons()

        greeting_responses = [
            "Hey there! How can I help you today?",
            "Hello 👋 What can I do for you?",
            "Hi! Need help with something?",
            "Hey! I'm here to assist you.",
            "Hello! How can I support you today?"
        ]

        def reply():
            display_message("Bot", random.choice(greeting_responses))

        bot_typing(reply)
        return

    # =========================
    # ML PREDICTION
    # =========================
    user_vec = vectorizer.transform([user_input])
    probabilities = model.predict_proba(user_vec)[0]

    top_indices = probabilities.argsort()[-3:][::-1]
    top_intents = [(model.classes_[i], probabilities[i]) for i in top_indices]

    # REMOVE GREETING FROM SUGGESTIONS (safe guard)
    top_intents = [t for t in top_intents if t[0] != "greeting"]

    clear_buttons()

    def show_suggestions():
        display_message("Bot", "Did you mean:")

        for intent, prob in top_intents:
            btn = tk.Button(
                button_frame,
                text=f"{intent_questions[intent]} ({prob:.2f})",
                command=lambda i=intent: handle_selection(i)
            )
            btn.pack(fill=tk.X, padx=5, pady=2)
            suggestion_buttons.append(btn)

    bot_typing(show_suggestions)


# =========================
# UI CONTROLS
# =========================
send_btn = tk.Button(window, text="Send", command=send_message)
send_btn.pack(pady=5)

entry.bind("<Return>", send_message)

# =========================
# WELCOME MESSAGE
# =========================
display_message("Bot", "Hello! I'm your IT Helpdesk Assistant.")
display_message("Bot", "Type your concern below or choose a suggestion.")

# =========================
# RUN
# =========================
window.mainloop()