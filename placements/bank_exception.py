    
bal=1000
w=int(input("enter your amount to withdraw:"))
try:
    if(w >bal):
        raise Exception("insufficient balance")
    if(w <= 0):
        raise Exception("invaid amt")
    else:
        bal=bal-w
        print(f"balance:{bal}")
except Exception as e:
    print(e)
         
        







