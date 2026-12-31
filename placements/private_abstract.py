# Problem Statement: Student Marks Management System
# Create a python program to manage student details and calculate their total marks and average.

# Requirements:
# - Store student name and marks.
# - Use private variables to protect student data.
# - Create a parent class called Person.
# - Create a child class called Student.
# - Use an abstract method to calculate results.
# - Display student details and results.
from abc import ABC,abstractmethod
class Person(ABC):
    
    def __init__(self,name):
        self.__name=name
        
        
    def get_Name(self):
        return self.__name
        
    @abstractmethod
    def calculate_mark(self):
        pass
    
class Student(Person):    
    
    
    def __init__(self,name,mark1,mark2,mark3):
        super().__init__(name)
        self.__mark1=mark1
        self.__mark2=mark2
        self.__mark3=mark3
        
        
    def calculate_mark(self):
        
        total = sum([self.__mark1,self.__mark2,self.__mark3])
        average = total/3
        
        
        print("Name: ",self.get_Name())
        print("Total Mark: ",total)
        print("Averag: ",average)

s = Student("java",50,40,60)
s.calculate_mark()