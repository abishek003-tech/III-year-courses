
c=5
l=2
tank=c
day=0
while(tank>0):
    tank=tank+1
    if(tank>c):
        tank=c
        tank=tank-day
        if(tank<=0):
            break
        day=day+1
print(day)
