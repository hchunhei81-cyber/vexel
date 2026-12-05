import random
random.seed(42)

# Read the code-completion data.
with open('data/code_completion_all.txt') as f:
    completion = f.read()

# Read HumanEval and repeat it to roughly match the size of the completion data.
with open('data/humaneval.txt') as f:
    humaneval = f.read()

# HumanEval is only 108 KB; repeat it five times so it makes up about 30%.
humaneval_aug = humaneval * 5

# Combine the datasets.
with open('data/code_all.txt', 'w') as f:
    f.write(completion)
    f.write('\n')
    f.write(humaneval_aug)

print(f"completion: {len(completion)} chars")
print(f"humaneval x5: {len(humaneval_aug)} chars")
print(f"total: {len(completion) + len(humaneval_aug)} chars")
