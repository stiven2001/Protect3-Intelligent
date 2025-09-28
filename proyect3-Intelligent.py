from collections import deque

# Base de conocimiento: Grafo con estaciones y sus conexiones
# Ahora con distancias expresadas en kilómetros
rutas = {
    'A': {'B': 3, 'C': 5},
    'B': {'D': 4, 'E': 6},
    'C': {'F': 2},
    'D': {'G': 3},
    'E': {'G': 2},
    'F': {'E': 1},
    'G': {}
}

# Regla lógica: Si hay conexión directa de A a B, entonces se puede viajar de A a B
def hay_conexion(origen, destino):
    return destino in rutas.get(origen, {})

# Algoritmo de búsqueda BFS que también calcula distancia total
def buscar_mejor_ruta_con_distancia(origen, destino):
    visitados = set()
    cola = deque([(origen, [origen], 0)])  # Cada elemento tiene: nodo actual, camino, distancia acumulada

    while cola:
        nodo_actual, camino, distancia = cola.popleft()
        if nodo_actual == destino:
            return camino, distancia
        visitados.add(nodo_actual)
        for vecino, km in rutas.get(nodo_actual, {}).items():
            if vecino not in visitados:
                cola.append((vecino, camino + [vecino], distancia + km))
    
    return None, 0  # Si no se encuentra ruta

# Ejecución
if __name__ == "__main__":
    origen = input("Ingrese la estación de origen: ").strip().upper()
    destino = input("Ingrese la estación de destino: ").strip().upper()

    if origen not in rutas or destino not in rutas:
        print("Una o ambas estaciones no existen en el sistema.")
    else:
        mejor_ruta, distancia_total = buscar_mejor_ruta_con_distancia(origen, destino)

        if mejor_ruta:
            print("\nMejor ruta encontrada:")
            print(" → ".join(mejor_ruta))
            print(f"Distancia total: {distancia_total} km")
        else:
            print("No se encontró una ruta entre las estaciones.")
