#hybrid inheritance
class parent():
    def car(self):
        print("parent1")
class child1(parent):
    def bike1(self):
        print("child1")
class child2(parent):
    def bike2(self):
        print("child1")
class child3(child1,child2):
    def truck(self):
        print("child3")
c=child3()
c.car()
c.bike1()
c.bike2()
c.truck()