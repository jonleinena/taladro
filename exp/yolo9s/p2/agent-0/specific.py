from loop import trial
trial('specific','Penalize broad class activation at fixed score using mean class logit residual',"""center = (-17.,-18.,-19.)[i]
w.sub_(.02*w.mean(0))
b.sub_(.02*(b.mean()-center))""")
