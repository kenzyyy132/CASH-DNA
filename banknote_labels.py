"""Interpret the original UCI codes without changing training labels."""
CLASS_NAMES = {0: "Genuine", 1: "Forged"}
LABEL_SOURCE = "https://jamesmccaffreyblog.com/2020/08/18/in-the-banknote-authentication-dataset-class-0-is-genuine-authentic/"

def class_name(label):
    return CLASS_NAMES[int(label)]

def class_label(label):
    return f"{class_name(label)} (Class {int(label)})"

def prediction_label(label):
    return "Likely genuine" if int(label) == 0 else "Suspected forgery" if int(label) == 1 else class_name(label)
