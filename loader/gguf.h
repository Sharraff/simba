add graph functionality(static graphs) to this runtime, with lazy graph creation(construction), building the graph,  graph trasversal, topological ordering, graph execution,  memory planning (Since the entire graph is known ahead of time, you can:

    allocate one large arena
    reuse temporary buffers
    free tensors once no longer needed), dispatch based execution, the code should be well documented and commented (also easily readable) and place definations and prototypes in the tensor_runtime.h header and put all graph functionality in graph.c





    i have started coming up with ideas for AI chips architecture, so hear me out. a vector unit, a matrix unit, a tensor unit and a control unit. 
    30 large (256 x 256 systolic arrays) tensor cores, 15 matrix cores and 15 vector cores, 
    a control unit, 100mb shared cache, 2mb of  cache per each tensor unit, 1mb for each matrix and vector unit. what do you think?