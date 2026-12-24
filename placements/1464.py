nums = [3, 4, 5, 2]
cnt = 0
max_num = max(nums)
for i in range(len(nums)):
  for j in range(i + 1, len(nums)):
    nums[i] = nums[i] + nums[j]
return i
  