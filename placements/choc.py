doller=15
bar=3
total_bars = doller // bar
wrappers = total_bars

while wrappers >= 3:
    new_bars = wrappers // 3
    total_bars += new_bars
    wrappers = wrappers % 3 + new_bars

print(total_bars)