a = int(input("Give your first number: "))
b = int(input("Give your second number: "))

print("Choices:")
print("enter + for addition")
print("enter - for subtraction")
print("enter * for multiplication")
print("enter / for division")

operation = input("Choose what you want to do: ")

if operation == "+":
    print(a + b)
elif operation == "-":
    print(a - b)
elif operation == "*":
    print(a * b)
elif operation == "/":
    if b == 0:
        print("Cannot divide by zero")
    else:
        print(a / b)
else:
    print("Invalid choice")