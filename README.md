[README.md](https://github.com/user-attachments/files/36835291/README.md)
# HausaMix

**Can a computer understand the way we mix Hausa and English?**
Though I have worked on machine learning in Python before, this problem felt different to me. So I started learning about it from different sources: my teacher and AI. This is my first work in this type of machine learning, and I see it as a good starting point.
## What made me curious
*"Ina jin ciwon kai tun yesterday"* is half Hausa, half English. Could a small model tell that this sentence is about health?
## What I am exploring
The model guesses a sentence's topic: education, healthcare, finance, transport, shopping or general. It learns from only 120 sentences.
I compared two ways of reading: **whole words** and **small pieces of words** (2 to 5 characters).
## What I am learning
| How it reads | Standard spelling | Plain b, d, k |
|---|---|---|
| Whole words | 49.5% | 50.3% |
| Small pieces | 62.1% | 59.5% |
Guessing would give about 17%. Small pieces did better, and typing without ɓ, ɗ and ƙ changed the results only a little.
On one test of 30 sentences, the model scored 63.3%. I trust the repeated tests in the table more. With so little data, this is only a beginning.
## What I still wonder
- Why do small pieces of words work better?
- Which sentences confuse the model, and why?
- What will change with sentences from many different people?
## Try it
    pip install -r requirements.txt
    python src/train.py
    python src/compare.py
    python src/predict.py "Ina jin ciwon kai tun yesterday."
## How I learned
Though I have worked on machine learning in Python before, this one sounded different to me. Working with Hausa mixed with English raised questions I wanted to understand, so I started learning about it from different sources, including my teacher and AI.
This is my first work in this type of machine learning. I am trying things, comparing results and asking why some ways work better than others. I don't have all the answers yet, but I see this as a good starting point, and I am curious to learn more.
Claude, an AI assistant by Anthropic, reviewed the project, suggested reading small pieces of words, check `src/compare.py`, corrected some spelling errors.
