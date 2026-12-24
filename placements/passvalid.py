import re
pwd=input("enter your password:")
if (len(pwd)<8):
    print("password must be at least 8 characters long")
elif re.search("[0-9]", pwd) is None or re.search("[a-zA-Z]", pwd) is None:
    print("password must contain at least one digit and one letter")
else:
    print("password is valid")
