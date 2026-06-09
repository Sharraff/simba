add graph functionality(static graphs) to this runtime, with lazy graph creation(construction), building the graph,  graph trasversal, topological ordering, graph execution,  memory planning (Since the entire graph is known ahead of time, you can:

    allocate one large arena
    reuse temporary buffers
    free tensors once no longer needed), dispatch based execution, the code should be well documented and commented (also easily readable) and place definations and prototypes in the tensor_runtime.h header and put all graph functionality in graph.c