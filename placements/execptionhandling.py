a = 10
b = 6

try:
    div = a / b
except Exception:
    print("invalid")
else:
    print(div)
finally:
    print("thank you")

# Use raise method
try:
    age = int(input("Enter age: "))
    if age <= 18:
        raise Exception("Age must be greater than 18")
except ValueError:
    print("Please enter a valid integer age.")
except Exception as error:
    print(error)
else:
    print("Age is valid.")
finally:
    print("Age check completed.") 