days=5
shared=5
tot_liked=0
for i in range(days):

   liked=shared//2
   tot_liked+=liked
   shared=liked*3

print(tot_liked)