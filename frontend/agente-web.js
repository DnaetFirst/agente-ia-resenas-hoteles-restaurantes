const formulario = document.querySelector("#analisis");
const estado = document.querySelector("#estado");
const resultado = document.querySelector("#resultado");
const acciones = document.querySelector("#acciones");

async function api(ruta, datos) {
    const respuesta = await fetch("/agente" + ruta, datos === undefined ? {} : {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(datos),
    });
    const contenido = await respuesta.json();
    if (!respuesta.ok) throw new Error(contenido.detalle || contenido.detail || "Operación fallida.");
    return contenido;
}

function elemento(padre, etiqueta, texto) {
    const nodo = document.createElement(etiqueta);
    nodo.textContent = texto;
    padre.append(nodo);
    return nodo;
}

function boton(padre, texto, operar) {
    const control = elemento(padre, "button", texto);
    control.onclick = async () => {
        control.disabled = true;
        try {
            await operar();
        } catch (error) {
            estado.textContent = error.message;
        } finally {
            control.disabled = false;
        }
    };
}

async function actualizarAcciones() {
    const lista = await api("/acciones");
    acciones.replaceChildren();
    if (!lista.length) elemento(acciones, "p", "Aún no hay acciones.");
    for (const accion of lista) {
        const ficha = elemento(acciones, "article", "");
        elemento(ficha, "strong", accion.estado);
        elemento(ficha, "blockquote", accion.evidencia);
        if (accion.estado === "pendiente") {
            const texto = elemento(ficha, "textarea", accion.original);
            texto.setAttribute("aria-label", "Acción de mejora");
            texto.maxLength = 350;
            const decidir = async (estadoFinal) => {
                const datos = estadoFinal === "aprobada" ? {estado: estadoFinal, texto: texto.value} : {estado: estadoFinal};
                await api("/acciones/" + accion.id + "/decision", datos);
                await actualizarAcciones();
            };
            boton(ficha, "Aprobar", () => decidir("aprobada"));
            boton(ficha, "Descartar", () => decidir("descartada"));
        } else {
            elemento(ficha, "p", accion.final || accion.original);
        }
    }
}

formulario.onsubmit = async (evento) => {
    evento.preventDefault();
    const control = formulario.querySelector("button");
    control.disabled = true;
    estado.textContent = "Analizando…";
    resultado.replaceChildren();
    try {
        const datos = await api("/analizar", {
            peticion: document.querySelector("#peticion").value.trim(),
            resenas: document.querySelector("#resenas").value.split(/\r?\n/).map(texto => texto.trim()).filter(Boolean),
        });
        estado.textContent = datos.mensaje;
        const prediccion = datos.traza.resultado;
        if (prediccion?.resumen) {
            const resumen = prediccion.resumen;
            elemento(resultado, "p", resumen.cantidad_positivas + " positivas · " + resumen.cantidad_negativas + " negativas");
            for (const item of prediccion.predicciones) {
                elemento(resultado, "p", "Reseña " + (item.indice + 1) + " · " + item.sentimiento);
            }
        } else if (prediccion) {
            elemento(resultado, "p", prediccion.sentimiento + " · Confianza " + (prediccion.confianza * 100).toFixed(1) + "%");
        }
        datos.hallazgos.forEach((hallazgo, indice) => {
            const ficha = elemento(resultado, "article", hallazgo.accion);
            elemento(ficha, "blockquote", hallazgo.evidencia);
            boton(ficha, "Crear borrador", async () => {
                await api("/acciones", {ejecucion: datos.traza.id, hallazgo: indice});
                await actualizarAcciones();
                acciones.scrollIntoView({block: "start"});
            });
        });
        const detalle = elemento(resultado, "details", "");
        elemento(detalle, "summary", "Registro de ejecución");
        elemento(detalle, "pre", JSON.stringify(datos.traza, null, 2));
    } catch (error) {
        estado.textContent = error.message;
    } finally {
        control.disabled = false;
    }
};
actualizarAcciones().catch(error => { estado.textContent = error.message; });
