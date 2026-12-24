inp="programming"
emp_dict={}
cnt=0
for i in inp:
    if (i not in emp_dict):
        emp_dict[i]=1
    else:
        emp_dict[i]+=1
print(emp_dict)