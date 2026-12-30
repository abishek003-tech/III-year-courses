from abc import ABC
class parent(ABC):
    def stud(self):
        pass
class child(parent):
    def __init__(self,name, m1, m2, m3):
        self.name=name
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3

    def stud(self):
        self.calc()

    def calc(self):
        tot = int(self.m1 + self.m2 + self.m3)
        avg = int(tot / 3)
        print("total:", tot)
        print("average:", avg)

name=input("enter your name:")
m1=float(input("enter m1:"))
m2=float(input("enter m2:"))
m3=float(input("enter m3:"))
mark = child(name,m1, m2, m3)
mark.calc()