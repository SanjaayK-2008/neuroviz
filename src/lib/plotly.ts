import Plotly from 'plotly.js/lib/core'
import contour from 'plotly.js/lib/contour'
import heatmap from 'plotly.js/lib/heatmap'
import scatter from 'plotly.js/lib/scatter'

Plotly.register([scatter, heatmap, contour])

export default Plotly
