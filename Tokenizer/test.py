import regex as re

def main():
    pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    text = "Hello, World"
    text = "I'm a student, don't you think? "
    text = "Hello world123 how are you!?"
    text = """
	for i in range(1, 101):
	    if i % 3 == 0 and i % 5 == 0:
	        print("FizzBuzz")
	    elif i % 3 == 0:
	        print("Fizz")
	    elif i % 5 == 0:
	        print("Buzz")
	    else:
	        print(i)
	"""
    matches = pat.findall(text)
    print(f"Text = {text}")
    print(f"Matches: {matches}")
    print(f"Number of chunks: {len(matches)}")

if __name__ == "__main__":
    main()
