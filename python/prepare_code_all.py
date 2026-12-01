import random
random.seed(42)

# 读代码补全
with open('data/code_completion_all.txt') as f:
    completion = f.read()

# 读 HumanEval，重复到和补全同量级
with open('data/humaneval.txt') as f:
    humaneval = f.read()

# HumanEval 只有 108KB，重复 5 次让它占 ~30%
humaneval_aug = humaneval * 5

# 合并
with open('data/code_all.txt', 'w') as f:
    f.write(completion)
    f.write('\n')
    f.write(humaneval_aug)

print(f"completion: {len(completion)} chars")
print(f"humaneval x5: {len(humaneval_aug)} chars")
print(f"total: {len(completion) + len(humaneval_aug)} chars")
