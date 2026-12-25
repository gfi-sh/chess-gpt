from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("data/tokenizer.json")

output = tokenizer.encode("Hello, y'all! BlackElo WhiteElo 1. e4 e5 2. ?")
print(output.tokens)
print(output.ids)
